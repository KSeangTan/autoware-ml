# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""HOTA counts of one class in one stream."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from jaxtyping import Bool, Float, Int64
from scipy.optimize import linear_sum_assignment

from autoware_ml.metrics.tracking3d.structures import (
    HOTA_LOCALIZATION_THRESHOLDS,
    HotaCounts,
    HotaCurve,
)
from autoware_ml.metrics.tracking3d.tracking_matcher import ClearMotMatch, stream_positions

_LOCALIZATION_THRESHOLDS = np.array(HOTA_LOCALIZATION_THRESHOLDS)
# A similarity this far below a threshold still reaches it, 0.2 mm at a match distance of 2 m.
# The suite hands over float32 centers, which round the distance of a box on a threshold by up
# to 1e-5 m at 100 m from the origin, a similarity of 5e-6 there.
_THRESHOLD_SLACK = 1e-4


@dataclass(frozen=True)
class _HotaFrame:
    """Boxes of one class in one frame, placed among the objects and the tracks of their stream.

    Attributes:
        gt_positions: Position of every ground truth box among the objects of the stream.
        pred_positions: Position of every tracked box among the tracks of the stream.
        similarity: Similarity of every ground truth and tracked box pair.
        left_out: Whether the CLEAR MOT match of the frame leaves the tracked box out.
    """

    gt_positions: Int64[np.ndarray, " num_gts"]
    pred_positions: Int64[np.ndarray, " num_preds"]
    similarity: Float[np.ndarray, "num_gts num_preds"]
    left_out: Bool[np.ndarray, " num_preds"]

    def pair(
        self, alignment: Float[np.ndarray, "num_objects num_tracks"]
    ) -> tuple[Int64[np.ndarray, " num_pairs"], Int64[np.ndarray, " num_pairs"]]:
        """Pair the boxes one to one with the largest total of alignment times similarity.

        Args:
            alignment: Alignment of every object and track of the stream.

        Returns:
            Indices of the ground truth and of the tracked box of every pair, among the boxes of
            the frame.
        """
        return linear_sum_assignment(
            alignment[np.ix_(self.gt_positions, self.pred_positions)] * self.similarity,
            maximize=True,
        )


@dataclass(frozen=True)
class HotaStream:
    """Boxes of one class over one stream, indexed by their object and their track.

    Attributes:
        num_objects: Objects of the stream.
        num_tracks: Tracks of the stream.
        frames: Frames of the stream that hold a box of the class, in time order.
    """

    num_objects: int
    num_tracks: int
    frames: list[_HotaFrame]

    @classmethod
    def from_matches(cls, matches: Sequence[ClearMotMatch]) -> Self:
        """Index the boxes of every frame among the objects and the tracks of the stream.

        Args:
            matches: CLEAR MOT match of the class in every frame of the stream that holds a box
                of it, in time order.

        Returns:
            The stream of the class.
        """
        num_objects, gt_positions = stream_positions([match.matcher.gt_ids for match in matches])
        num_tracks, pred_positions = stream_positions([match.matcher.pred_ids for match in matches])
        return cls(
            num_objects=num_objects,
            num_tracks=num_tracks,
            frames=[
                _HotaFrame(
                    gt_positions=frame_gt_positions,
                    pred_positions=frame_pred_positions,
                    similarity=match.matcher.similarity,
                    left_out=np.isin(np.arange(frame_pred_positions.shape[0]), match.left_out),
                )
                for frame_gt_positions, frame_pred_positions, match in zip(
                    gt_positions, pred_positions, matches, strict=True
                )
            ],
        )

    def num_gt_boxes(self) -> Int64[np.ndarray, " num_objects"]:
        """Ground truth boxes of every object."""
        return np.bincount(
            np.concatenate([frame.gt_positions for frame in self.frames]),
            minlength=self.num_objects,
        )

    def num_pred_boxes(self) -> Int64[np.ndarray, " num_tracks"]:
        """Tracked boxes of every track, left out or not."""
        return np.bincount(
            np.concatenate([frame.pred_positions for frame in self.frames]),
            minlength=self.num_tracks,
        )

    def num_kept_pred_boxes(self) -> Int64[np.ndarray, " num_tracks"]:
        """Tracked boxes of every track that are not left out."""
        return np.bincount(
            np.concatenate([frame.pred_positions[~frame.left_out] for frame in self.frames]),
            minlength=self.num_tracks,
        )

    def alignment(self) -> Float[np.ndarray, "num_objects num_tracks"]:
        """Tell how much every object and track share over the stream.

        An object and a track share, in every frame that holds a box of both, the similarity of
        the two boxes over the similarity either has with any box. Their alignment is what they
        share over the frames that hold a box of either. Every box of a track weighs in, left
        out or not, so the alignment does not depend on the ignored boxes.

        Returns:
            Alignment of every object and track, between 0 and 1.
        """
        shared = np.zeros((self.num_objects, self.num_tracks))
        for frame in self.frames:
            either = (
                frame.similarity.sum(axis=0, keepdims=True)
                + frame.similarity.sum(axis=1, keepdims=True)
                - frame.similarity
            )
            shared[np.ix_(frame.gt_positions, frame.pred_positions)] += np.divide(
                frame.similarity, either, out=np.zeros_like(frame.similarity), where=either > 0
            )
        # Every object and track holds a box and shares at most one per frame, so the frames of
        # either are never zero
        return shared / (self.num_gt_boxes()[:, None] + self.num_pred_boxes()[None] - shared)

    def curve(self) -> HotaCurve:
        """Pair the boxes of the stream and count at every localization threshold.

        A frame pairs its boxes one to one with the largest total of alignment times similarity,
        and a pair matches at the thresholds its similarity reaches.

        A tracked box the CLEAR MOT match of its frame leaves out, as ``Mota`` does, is paired as
        any other box, so the pairing is that of the stream without its ignored boxes. At a
        threshold where the box has no match it counts as neither a false positive nor a box of
        its track. A frame has one pairing for every threshold: where a left out box gets the
        object, the object is a miss at the thresholds above the similarity of the two, and the
        box CLEAR MOT paired with it is a false positive there.

        Returns:
            Counts of the class in the stream at every localization threshold.
        """
        alignment = self.alignment()
        num_thresholds = _LOCALIZATION_THRESHOLDS.shape[0]
        similarity_sum = np.zeros(num_thresholds)
        # Boxes of every track that count at a threshold: a left out box counts where it matches
        num_counted_boxes = np.tile(self.num_kept_pred_boxes(), (num_thresholds, 1))
        # Threshold, object and track of every match
        matched: list[np.ndarray] = [np.zeros((0, 3), dtype=np.int64)]
        for frame in self.frames:
            gt_indices, pred_indices = frame.pair(alignment)
            pair_similarity = frame.similarity[gt_indices, pred_indices]
            reached = pair_similarity[None] >= _LOCALIZATION_THRESHOLDS[:, None] - _THRESHOLD_SLACK
            threshold_indices, pair_indices = np.nonzero(reached)
            match_objects = frame.gt_positions[gt_indices[pair_indices]]
            match_tracks = frame.pred_positions[pred_indices[pair_indices]]
            matched.append(np.stack([threshold_indices, match_objects, match_tracks], axis=1))
            # A track has one box per frame, so no entry repeats
            match_left_out = frame.left_out[pred_indices[pair_indices]]
            num_counted_boxes[threshold_indices[match_left_out], match_tracks[match_left_out]] += 1
            similarity_sum += (reached * pair_similarity).sum(axis=1)
        matches = np.concatenate(matched)
        tp = np.bincount(matches[:, 0], minlength=num_thresholds)
        fn = self.num_gt_boxes().sum() - tp
        fp = num_counted_boxes.sum(axis=1) - tp

        # An object and a track match in several frames: the matches of every pair at a threshold
        pairs, num_pair_matches = np.unique(matches, axis=0, return_counts=True)
        pair_thresholds = pairs[:, 0]
        num_object_boxes = self.num_gt_boxes()[pairs[:, 1]]
        num_track_boxes = num_counted_boxes[pair_thresholds, pairs[:, 2]]
        # Every match of a pair has the association scores of the pair
        squared = num_pair_matches * num_pair_matches
        association_sum = np.bincount(
            pair_thresholds,
            weights=squared / (num_object_boxes + num_track_boxes - num_pair_matches),
            minlength=num_thresholds,
        )
        association_recall_sum = np.bincount(
            pair_thresholds, weights=squared / num_object_boxes, minlength=num_thresholds
        )
        association_precision_sum = np.bincount(
            pair_thresholds, weights=squared / num_track_boxes, minlength=num_thresholds
        )
        return HotaCurve(
            counts=tuple(
                HotaCounts(
                    tp=int(tp[index]),
                    fp=int(fp[index]),
                    fn=int(fn[index]),
                    association_sum=float(association_sum[index]),
                    association_recall_sum=float(association_recall_sum[index]),
                    association_precision_sum=float(association_precision_sum[index]),
                    similarity_sum=float(similarity_sum[index]),
                )
                for index in range(num_thresholds)
            )
        )
