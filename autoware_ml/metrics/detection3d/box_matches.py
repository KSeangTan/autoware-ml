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

"""Matches of the frames of one rank, written box by box to ``detection_matches``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float32, Float64, Int64

from autoware_ml.metrics.detection3d.matching import GreedyMatcher, cost_function
from autoware_ml.metrics.detection3d.naming import label_metric_name
from autoware_ml.metrics.detection3d.structures import Detection3DSample
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.reader import MatchBucket
from autoware_ml.metrics.results.schemas import (
    BoxKind,
    MatchStatus,
    ResultTable,
    matched_id_column,
    matched_score_column,
    status_column,
)
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.types.metrics import MatchCost

_STATUSES = tuple(MatchStatus)
_STATUS_CODE = {status: code for code, status in enumerate(_STATUSES)}
_KINDS = tuple(BoxKind)


class _FlatBoxes(NamedTuple):
    """Boxes of one kind of every frame, frame after frame.

    Attributes:
        frames: Position of the frame of every box among the samples, ascending.
        boxes: Box rows.
        labels: Class index of every box.
        ids: Row of every box in its frame, zeros for the ignored boxes, which nothing refers to.
        scores: Confidence of every prediction, zeros for ground truth boxes.
    """

    frames: Int64[np.ndarray, " num_boxes"]
    boxes: Float64[np.ndarray, "num_boxes num_box_params"]
    labels: Int64[np.ndarray, " num_boxes"]
    ids: Int64[np.ndarray, " num_boxes"]
    scores: Float32[np.ndarray, " num_boxes"]

    @classmethod
    def from_columns(
        cls,
        boxes: Sequence[torch.Tensor],
        labels: Sequence[torch.Tensor],
        ids: Sequence[torch.Tensor] | None = None,
        scores: Sequence[torch.Tensor] | None = None,
    ) -> _FlatBoxes:
        """Join the boxes of the frames."""
        counts = [len(frame_boxes) for frame_boxes in boxes]
        return cls(
            frames=np.repeat(np.arange(len(boxes)), counts),
            boxes=torch.cat(list(boxes)).numpy().astype(np.float64),
            labels=torch.cat(list(labels)).numpy(),
            ids=torch.cat(list(ids)).numpy() if ids else np.zeros(sum(counts), dtype=np.int64),
            scores=(
                torch.cat(list(scores)).numpy()
                if scores
                else np.zeros(sum(counts), dtype=np.float32)
            ),
        )

    def select(self, mask: Bool[np.ndarray, " num_boxes"]) -> _FlatBoxes:
        """The boxes of a mask."""
        return _FlatBoxes(*(column[mask] for column in self))

    def split(
        self, frames: Int64[np.ndarray, " num_frames"]
    ) -> Sequence[Float64[np.ndarray, "frame_boxes num_box_params"]]:
        """The boxes of some frames, one array per frame."""
        starts = np.searchsorted(self.frames, frames, side="left").tolist()
        ends = np.searchsorted(self.frames, frames, side="right").tolist()
        return [self.boxes[start:end] for start, end in zip(starts, ends, strict=True)]


class BoxMatches(NamedTuple):
    """Outcome of every prediction and ground truth box of one class at one threshold.

    Attributes:
        pred_status: Code of the :class:`MatchStatus` of every prediction.
        pred_match: Ground truth box a prediction matches, -1 without one.
        gt_status: Code of the :class:`MatchStatus` of every ground truth box.
        gt_match: Prediction a ground truth box is matched with, -1 without one.
    """

    pred_status: Int64[np.ndarray, " num_predictions"]
    pred_match: Int64[np.ndarray, " num_predictions"]
    gt_status: Int64[np.ndarray, " num_gt_boxes"]
    gt_match: Int64[np.ndarray, " num_gt_boxes"]


class BoxMatchWriter:
    """Matches the boxes of this rank and writes them to ``detection_matches``."""

    def __init__(
        self,
        writer: ResultWriter,
        frames: FrameLog,
        class_names: tuple[str, ...] | None,
        match_cost: MatchCost,
    ) -> None:
        """Keep what the buckets of a suite share.

        Args:
            writer: Writer of the result files of this rank.
            frames: Frames this rank evaluated.
            class_names: Class names in label order, ``None`` for a suite without names.
            match_cost: Cost the matching pairs boxes by.
        """
        self._writer = writer
        self._frames = frames
        self._class_names = class_names
        self._match_cost = match_cost

    def write(
        self,
        bucket: MatchBucket,
        samples: Sequence[Detection3DSample],
        thresholds: Sequence[float],
    ) -> None:
        """Match the samples of one bucket and write a row for every box.

        Args:
            bucket: Suite, slice and range window of the samples.
            samples: The boxes of the bucket, with their ids.
            thresholds: Match thresholds the metrics of the bucket read.
        """
        if not samples:
            return
        pred = _FlatBoxes.from_columns(
            [sample.pred_boxes for sample in samples],
            [sample.pred_labels for sample in samples],
            ids=[sample.pred_ids for sample in samples],
            scores=[sample.pred_scores for sample in samples],
        )
        gt = _FlatBoxes.from_columns(
            [sample.gt_boxes for sample in samples],
            [sample.gt_labels for sample in samples],
            ids=[sample.gt_ids for sample in samples],
        )
        ignored = _FlatBoxes.from_columns(
            [sample.ignored_gt_boxes for sample in samples],
            [sample.ignored_gt_labels for sample in samples],
        )
        frame_ids = np.array([sample.frame_id for sample in samples], dtype=np.int64)
        # A label outside the class names gets rows too, the box totals count it
        for label in np.union1d(pred.labels, gt.labels).tolist():
            label_pred = pred.select(pred.labels == label)
            label_gt = gt.select(gt.labels == label)
            outcomes = self._match(
                label_pred, label_gt, ignored.select(ignored.labels == label), thresholds
            )
            is_named = self._class_names is not None and 0 <= label < len(self._class_names)
            num_pred, num_gt = len(label_pred.frames), len(label_gt.frames)
            num_rows = num_pred + num_gt
            is_pred = np.arange(num_rows) < num_pred
            box_ids = np.concatenate([label_pred.ids, label_gt.ids])
            row_frames = frame_ids[np.concatenate([label_pred.frames, label_gt.frames])]
            columns = {
                **self._frames.columns_of(row_frames.tolist()),
                "suite": self._constant(bucket.suite, num_rows),
                "slice": self._constant(bucket.slice_name, num_rows),
                "window": self._constant(bucket.window, num_rows),
                "label": pa.array(np.full(num_rows, label, dtype=np.int32)),
                "class_name": self._constant(
                    label_metric_name(label, self._class_names if is_named else None), num_rows
                ),
                "kind": self._coded(np.where(is_pred, 0, 1), _KINDS),
                "pred_id": pa.array(box_ids, pa.int32(), mask=~is_pred),
                "gt_id": pa.array(box_ids, pa.int32(), mask=is_pred),
                "score": pa.array(
                    np.concatenate([label_pred.scores, label_gt.scores]),
                    pa.float32(),
                    mask=~is_pred,
                ),
            }
            for threshold, outcome in zip(thresholds, outcomes, strict=True):
                columns |= self._match_columns(threshold, outcome, label_pred, label_gt)
            self._writer.write(ResultTable.DETECTION_MATCHES, columns)

    def _match(
        self,
        pred: _FlatBoxes,
        gt: _FlatBoxes,
        ignored: _FlatBoxes,
        thresholds: Sequence[float],
    ) -> Sequence[BoxMatches]:
        """Match the predictions of one class with its ground truth, every frame on its own.

        The matching is the one of :class:`~autoware_ml.metrics.detection3d.matching.PreparedLabel`.
        No pair crosses a frame, so the frames of a rank match alike whatever the other ranks hold.

        Args:
            pred: Predictions of the class.
            gt: Counted ground truth boxes of the class.
            ignored: Ground truth boxes of the class the suite ignores.
            thresholds: Match thresholds in meters.

        Returns:
            The outcome per threshold, boxes referred to by their position in ``pred`` and ``gt``.
        """
        cost = cost_function(self._match_cost)
        frames = np.unique(pred.frames)
        pred_frames = pred.split(frames)
        matcher = GreedyMatcher(
            [cost(p, g) for p, g in zip(pred_frames, gt.split(frames), strict=True)],
            [cost(p, i) for p, i in zip(pred_frames, ignored.split(frames), strict=True)],
            pred.scores,
        )
        # The matcher numbers the ground truth boxes of the frames with predictions only
        gt_positions = np.flatnonzero(np.isin(gt.frames, frames))
        outcomes = []
        for threshold in thresholds:
            match = matcher.match(threshold)
            pred_status = np.full(len(match.is_tp), _STATUS_CODE[MatchStatus.FALSE_POSITIVE])
            pred_status[match.ignored] = _STATUS_CODE[MatchStatus.IGNORED]
            pred_status[match.is_tp] = _STATUS_CODE[MatchStatus.TRUE_POSITIVE]
            pred_match = np.full(len(match.is_tp), -1, dtype=np.int64)
            pred_match[match.is_tp] = gt_positions[match.matched_gt_index[match.is_tp]]
            gt_match = np.full(len(gt.frames), -1, dtype=np.int64)
            gt_match[pred_match[match.is_tp]] = np.flatnonzero(match.is_tp)
            gt_status = np.where(
                gt_match >= 0,
                _STATUS_CODE[MatchStatus.MATCHED],
                _STATUS_CODE[MatchStatus.FALSE_NEGATIVE],
            )
            outcomes.append(BoxMatches(pred_status, pred_match, gt_status, gt_match))
        return outcomes

    def _match_columns(
        self, threshold: float, outcome: BoxMatches, pred: _FlatBoxes, gt: _FlatBoxes
    ) -> dict[str, pa.Array]:
        """The match columns of one threshold, the predictions first.

        Args:
            threshold: Match threshold in meters.
            outcome: Outcome of the matching at the threshold.
            pred: The predictions that were matched.
            gt: The ground truth boxes that were matched.

        Returns:
            The columns by name.
        """
        pred_hit, gt_hit = outcome.pred_match >= 0, outcome.gt_match >= 0
        matched_ids = np.zeros(len(pred_hit) + len(gt_hit), dtype=np.int64)
        matched_ids[: len(pred_hit)][pred_hit] = gt.ids[outcome.pred_match[pred_hit]]
        matched_ids[len(pred_hit) :][gt_hit] = pred.ids[outcome.gt_match[gt_hit]]
        matched_scores = np.zeros(len(matched_ids), dtype=np.float32)
        matched_scores[len(pred_hit) :][gt_hit] = pred.scores[outcome.gt_match[gt_hit]]
        return {
            status_column(threshold): self._coded(
                np.concatenate([outcome.pred_status, outcome.gt_status]), _STATUSES
            ),
            matched_id_column(threshold): pa.array(
                matched_ids, pa.int32(), mask=~np.concatenate([pred_hit, gt_hit])
            ),
            matched_score_column(threshold): pa.array(
                matched_scores,
                pa.float32(),
                mask=~np.concatenate([np.zeros(len(pred_hit), dtype=bool), gt_hit]),
            ),
        }

    @staticmethod
    def _coded(codes: np.ndarray, values: Sequence[BoxKind | MatchStatus]) -> pa.Array:
        """A text column from the position of every value in ``values``."""
        return pa.DictionaryArray.from_arrays(
            pa.array(codes, pa.int32()), pa.array([value.value for value in values], pa.string())
        )

    @staticmethod
    def _constant(value: str, num_rows: int) -> pa.Array:
        """A text column holding one value."""
        return pa.DictionaryArray.from_arrays(
            pa.array(np.zeros(num_rows, dtype=np.int32)), pa.array([value], pa.string())
        )
