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


"""Counts of the tracking metrics in one stream, all from one CLEAR MOT match of it."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from jaxtyping import Bool
from scipy.optimize import linear_sum_assignment

from autoware_ml.metrics.tracking3d.hota_stream import HotaStream
from autoware_ml.metrics.tracking3d.structures import (
    ClearMotCounts,
    HotaCurve,
    IdentityCounts,
    TrackingFrame,
)
from autoware_ml.metrics.tracking3d.tracking_matcher import (
    ClearMotMatch,
    ClearMotStreamMatcher,
    stream_positions,
)


class ClearMotEvents(NamedTuple):
    """What happened to the ground truth boxes of one class in one frame.

    Attributes:
        first_seen: Whether the object of the box had no box in the stream before.
        id_switches: Whether the box is matched to another track than its object was last.
        fragmentations: Whether the box is matched, its object was matched before, but not in its
            previous frame.
    """

    first_seen: Bool[np.ndarray, " num_gts"]
    id_switches: Bool[np.ndarray, " num_gts"]
    fragmentations: Bool[np.ndarray, " num_gts"]


class ClassFrameMatch(NamedTuple):
    """One class in one frame of a stream.

    Attributes:
        match: CLEAR MOT match of the boxes.
        events: Events of the ground truth boxes.
    """

    match: ClearMotMatch
    events: ClearMotEvents


class _ObjectHistory:
    """Follows the objects of one stream, to tell their ID switches and fragmentations."""

    def __init__(self) -> None:
        """Start a stream without an object."""
        self._last_tracks: dict[int, int] = {}
        self._was_matched: dict[int, bool] = {}

    def advance(self, match: ClearMotMatch) -> ClearMotEvents:
        """Add the next frame of a class.

        Args:
            match: CLEAR MOT match of the class in the frame.

        Returns:
            The events of the ground truth boxes.
        """
        gt_ids, pred_ids = match.matcher.gt_ids.tolist(), match.matcher.pred_ids
        events = ClearMotEvents(
            first_seen=np.zeros(len(gt_ids), dtype=bool),
            id_switches=np.zeros(len(gt_ids), dtype=bool),
            fragmentations=np.zeros(len(gt_ids), dtype=bool),
        )
        for gt_index, gt_id in enumerate(gt_ids):
            events.first_seen[gt_index] = gt_id not in self._was_matched
            is_matched = gt_index in match.pairs
            if is_matched:
                track_id = int(pred_ids[match.pairs[gt_index]])
                if gt_id in self._last_tracks:
                    events.id_switches[gt_index] = self._last_tracks[gt_id] != track_id
                    events.fragmentations[gt_index] = not self._was_matched[gt_id]
                self._last_tracks[gt_id] = track_id
            self._was_matched[gt_id] = is_matched
        return events


class TrackingStreamMatch:
    """CLEAR MOT match of one stream at one score threshold, and what the metrics count from it.

    The stream is matched once, when the object is built. Every count reads that match.

    Attributes:
        classes: Frames of every class by class, in class order and then in time order. A class
            takes part in the frames that hold a ground truth or a tracked box of it.
    """

    def __init__(
        self, frames: Sequence[TrackingFrame], match_distance: float, score_threshold: float
    ) -> None:
        """Match the stream.

        Args:
            frames: Frames of the stream in time order.
            match_distance: Largest BEV center distance of a match in meters.
            score_threshold: Score from which a tracked box counts.
        """
        history = _ObjectHistory()
        classes: dict[int, list[ClassFrameMatch]] = {}
        for matches in ClearMotStreamMatcher.match_stream(frames, match_distance, score_threshold):
            for label, match in matches.items():
                classes.setdefault(label, []).append(ClassFrameMatch(match, history.advance(match)))
        self.classes: Mapping[int, Sequence[ClassFrameMatch]] = dict(sorted(classes.items()))

    def clear_mot_counts(self, label: int) -> ClearMotCounts:
        """Count the CLEAR MOT events of a class.

        A tracked box left out of the match counts as neither a match nor a false positive.

        Args:
            label: Class of the stream.

        Returns:
            The event counts.
        """
        frames = self.classes[label]
        num_gt = sum(frame.match.matcher.gt_ids.shape[0] for frame in frames)
        tp = sum(len(frame.match.pairs) for frame in frames)
        return ClearMotCounts(
            tp=tp,
            fp=sum(frame.match.unpaired.size - frame.match.left_out.size for frame in frames),
            fn=num_gt - tp,
            id_switches=sum(int(frame.events.id_switches.sum()) for frame in frames),
            fragmentations=sum(int(frame.events.fragmentations.sum()) for frame in frames),
            num_gt=num_gt,
            num_gt_tracks=sum(int(frame.events.first_seen.sum()) for frame in frames),
            # In double precision, the centers of the suite are float32
            match_distance_sum=math.fsum(
                float(frame.match.matcher.distance[gt_index, pred_index])
                for frame in frames
                for gt_index, pred_index in frame.match.pairs.items()
            ),
        )

    def identity_counts(self, label: int) -> IdentityCounts:
        """Pair the objects and the tracks of a class over the stream and count the matches.

        An object and a track overlap in every frame that holds a box of both within reach. The
        pairing gives every object at most one track and every track at most one object, with the
        largest total overlap. A tracked box outside the overlap of its pair is a false positive,
        unless the CLEAR MOT match of its frame leaves it out as ``Mota`` does.

        Args:
            label: Class of the stream.

        Returns:
            The identity counts.
        """
        matches = [frame.match for frame in self.classes[label]]
        matchers = [match.matcher for match in matches]
        # Position of the boxes of every frame among the objects and the tracks of the stream
        num_gt_ids, gt_positions = stream_positions([matcher.gt_ids for matcher in matchers])
        num_pred_ids, pred_positions = stream_positions([matcher.pred_ids for matcher in matchers])
        positions = [
            np.ix_(gt_position, pred_position)
            for gt_position, pred_position in zip(gt_positions, pred_positions, strict=True)
        ]
        overlap = np.zeros((num_gt_ids, num_pred_ids), dtype=np.int64)
        for matcher, position in zip(matchers, positions, strict=True):
            overlap[position] += matcher.reachable
        # The ground truth boxes are fixed, so the largest overlap is the fewest misses. The left
        # out boxes do not weigh in.
        paired = np.zeros(overlap.shape, dtype=bool)
        paired[linear_sum_assignment(overlap, maximize=True)] = True

        counts = IdentityCounts()
        for match, position in zip(matches, positions, strict=True):
            identity_matches = paired[position] & match.matcher.reachable
            unmatched = np.flatnonzero(~identity_matches.any(axis=0))
            num_matches = int(identity_matches.sum())
            counts.idtp += num_matches
            counts.idfn += int(match.matcher.gt_ids.shape[0]) - num_matches
            counts.idfp += int(np.setdiff1d(unmatched, match.left_out).size)
        return counts

    def hota_curve(self, label: int) -> HotaCurve:
        """Count the HOTA matches of a class at every localization threshold.

        Args:
            label: Class of the stream.

        Returns:
            The counts.
        """
        return HotaStream.from_matches([frame.match for frame in self.classes[label]]).curve()
