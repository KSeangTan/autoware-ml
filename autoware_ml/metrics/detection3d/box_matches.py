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

"""Matches of the frames of one rank, as the rows of ``detection_matches``."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import ClassVar, NamedTuple, Self

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float32, Float64, Int64

from autoware_ml.metrics.detection3d.matching import (
    GreedyMatcher,
    cost_function,
    match_errors,
    sample_ttc,
)
from autoware_ml.metrics.detection3d.naming import label_metric_name
from autoware_ml.metrics.detection3d.schemas import BoxKind, DetectionMatchesTable
from autoware_ml.metrics.detection3d.structures import Detection3DSample, MatchErrors
from autoware_ml.metrics.results.frame_log import FrameColumns, FrameLog
from autoware_ml.metrics.results.reader import MatchBucket
from autoware_ml.metrics.results.schemas import MatchStatus
from autoware_ml.metrics.results.workers import EvaluationTask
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
        return _FlatBoxes._make(column[mask] for column in self)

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

    def select(
        self,
        pred: Bool[np.ndarray, " num_predictions"],
        gt: Bool[np.ndarray, " num_gt_boxes"],
    ) -> BoxMatches:
        """The outcome of some boxes. The boxes they match keep their position."""
        return BoxMatches(
            self.pred_status[pred], self.pred_match[pred], self.gt_status[gt], self.gt_match[gt]
        )


class BoxMatchRows(NamedTuple):
    """Rows of ``detection_matches`` of some frames in one bucket.

    Attributes:
        bucket: Suite, slice and range window of the rows.
        by_label: Rows of every class with a box.
    """

    bucket: MatchBucket
    by_label: Mapping[int, pa.Table]

    @staticmethod
    def write(rows: Iterable[BoxMatchRows], writer: ResultWriter) -> None:
        """Write the rows, those of one class and bucket as one row group.

        Args:
            rows: The rows, the ones of a bucket one after the other.
            writer: Writer of the result files of this rank.
        """
        for _, parts in groupby(rows, key=lambda part: part.bucket):
            tables: dict[int, list[pa.Table]] = {}
            for part in parts:
                for label, table in part.by_label.items():
                    tables.setdefault(label, []).append(table)
            for label in sorted(tables):
                table = pa.concat_tables(tables[label]).unify_dictionaries().combine_chunks()
                writer.write(DetectionMatchesTable, dict(zip(table.column_names, table.columns)))


@dataclass(frozen=True)
class BoxMatchTask(EvaluationTask[BoxMatchRows]):
    """Matches the boxes of some frames in one bucket.

    Attributes:
        bucket: Suite, slice and range window of the boxes.
        table: The table with the match columns the metrics of the bucket read.
        frames: Columns of the frames, which the boxes name by position.
        pred: The predictions.
        gt: The counted ground truth boxes.
        ignored: The ground truth boxes the suite ignores.
        pred_ttc: Time-to-collision of every prediction, empty unless a metric reads it.
        gt_ttc: Time-to-collision of every ground truth box, empty unless a metric reads it.
        class_names: Class names in label order, ``None`` for a suite without names.
        match_cost: Cost the matching within the classes pairs boxes by.
    """

    # Frames matched by one task. No pair of boxes crosses a frame, so it changes no match.
    FRAMES_PER_TASK: ClassVar[int] = 250

    bucket: MatchBucket
    table: DetectionMatchesTable
    frames: FrameColumns
    pred: _FlatBoxes
    gt: _FlatBoxes
    ignored: _FlatBoxes
    pred_ttc: Float64[np.ndarray, " num_predictions"]
    gt_ttc: Float64[np.ndarray, " num_gt_boxes"]
    class_names: tuple[str, ...] | None
    match_cost: MatchCost

    @classmethod
    def split(
        cls,
        bucket: MatchBucket,
        samples: Sequence[Detection3DSample],
        table: DetectionMatchesTable,
        frames: FrameLog,
        class_names: tuple[str, ...] | None,
        match_cost: MatchCost,
    ) -> Iterator[Self]:
        """Split the samples of a bucket into tasks.

        Args:
            bucket: Suite, slice and range window of the samples.
            samples: The boxes of the bucket, with their ids.
            table: The table with the match columns the metrics of the bucket read.
            frames: Frames this rank evaluated.
            class_names: Class names in label order, ``None`` for a suite without names.
            match_cost: Cost the matching within the classes pairs boxes by.

        Yields:
            The tasks, in the order of the samples.

        Raises:
            ValueError: If a metric reads the time-to-collision and the samples carry none.
        """
        for start in range(0, len(samples), cls.FRAMES_PER_TASK):
            part = samples[start : start + cls.FRAMES_PER_TASK]
            ttc = [sample_ttc(sample) for sample in part] if table.ttc else []
            yield cls(
                bucket=bucket,
                table=table,
                frames=frames.select([sample.frame_id for sample in part]),
                pred=_FlatBoxes.from_columns(
                    [sample.pred_boxes for sample in part],
                    [sample.pred_labels for sample in part],
                    ids=[sample.pred_ids for sample in part],
                    scores=[sample.pred_scores for sample in part],
                ),
                gt=_FlatBoxes.from_columns(
                    [sample.gt_boxes for sample in part],
                    [sample.gt_labels for sample in part],
                    ids=[sample.gt_ids for sample in part],
                ),
                ignored=_FlatBoxes.from_columns(
                    [sample.ignored_gt_boxes for sample in part],
                    [sample.ignored_gt_labels for sample in part],
                ),
                pred_ttc=np.concatenate([np.zeros(0)] + [frame.pred for frame in ttc]),
                gt_ttc=np.concatenate([np.zeros(0)] + [frame.gt for frame in ttc]),
                class_names=class_names,
                match_cost=match_cost,
            )

    def run(self) -> BoxMatchRows:
        """Match the boxes and describe each of them by a row.

        Returns:
            The rows.
        """
        bucket, table, pred, gt, ignored = (
            self.bucket,
            self.table,
            self.pred,
            self.gt,
            self.ignored,
        )
        rows = {}
        class_agnostic = self._match(
            pred, gt, ignored, table.class_agnostic_thresholds, MatchCost.CENTER
        )
        # A label outside the class names gets rows too, the box totals count it
        for label in np.union1d(pred.labels, gt.labels).tolist():
            pred_mask, gt_mask = pred.labels == label, gt.labels == label
            label_pred, label_gt = pred.select(pred_mask), gt.select(gt_mask)
            outcomes = self._match(
                label_pred,
                label_gt,
                ignored.select(ignored.labels == label),
                table.thresholds,
                self.match_cost,
            )
            is_named = self.class_names is not None and 0 <= label < len(self.class_names)
            num_pred, num_gt = len(label_pred.frames), len(label_gt.frames)
            num_rows = num_pred + num_gt
            is_pred = np.arange(num_rows) < num_pred
            box_ids = np.concatenate([label_pred.ids, label_gt.ids])
            columns = self.frames.take(np.concatenate([label_pred.frames, label_gt.frames]))
            columns |= {
                "suite": self._constant(bucket.suite, num_rows),
                "slice": self._constant(bucket.slice_name, num_rows),
                "window": self._constant(bucket.window, num_rows),
                "label": pa.array(np.full(num_rows, label, dtype=np.int32)),
                "class_name": self._constant(
                    label_metric_name(label, self.class_names if is_named else None), num_rows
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
            if table.ttc:
                row_ttc = np.concatenate([self.pred_ttc[pred_mask], self.gt_ttc[gt_mask]])
                columns["ttc"] = pa.array(row_ttc.astype(np.float32))
            for threshold, outcome in zip(table.thresholds, outcomes, strict=True):
                columns |= self._match_columns(threshold, outcome, label_pred, label_gt)
                if threshold in table.error_thresholds:
                    columns |= self._error_columns(threshold, outcome, label_pred, label_gt)
            for threshold, every_class in zip(
                table.class_agnostic_thresholds, class_agnostic, strict=True
            ):
                outcome = every_class.select(pred_mask, gt_mask)
                columns |= {
                    DetectionMatchesTable.class_agnostic_column(name): column
                    for name, column in self._match_columns(threshold, outcome, pred, gt).items()
                }
                columns[DetectionMatchesTable.matched_label_column(threshold)] = (
                    self._matched_labels(outcome, pred, gt)
                )
            rows[label] = pa.table(columns)
        return BoxMatchRows(bucket, rows)

    @staticmethod
    def _match(
        pred: _FlatBoxes,
        gt: _FlatBoxes,
        ignored: _FlatBoxes,
        thresholds: Sequence[float],
        match_cost: MatchCost,
    ) -> Sequence[BoxMatches]:
        """Match predictions with ground truth, every frame on its own.

        The matching is the one of :class:`~autoware_ml.metrics.detection3d.matching.PreparedLabel`
        for the boxes of one class, and the class-agnostic one for the boxes of all classes. No pair
        crosses a frame, so the frames of a rank match alike whatever the other ranks hold.

        Args:
            pred: The predictions.
            gt: The counted ground truth boxes.
            ignored: The ground truth boxes the suite ignores.
            thresholds: Match thresholds in meters.
            match_cost: Cost the matching pairs boxes by.

        Returns:
            The outcome per threshold, boxes referred to by their position in ``pred`` and ``gt``.
        """
        cost = cost_function(match_cost)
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
            outcome: Outcome of the boxes of the rows.
            pred: The predictions ``outcome.gt_match`` refers to.
            gt: The ground truth boxes ``outcome.pred_match`` refers to.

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
            DetectionMatchesTable.status_column(threshold): self._coded(
                np.concatenate([outcome.pred_status, outcome.gt_status]), _STATUSES
            ),
            DetectionMatchesTable.matched_id_column(threshold): pa.array(
                matched_ids, pa.int32(), mask=~np.concatenate([pred_hit, gt_hit])
            ),
            DetectionMatchesTable.matched_score_column(threshold): pa.array(
                matched_scores,
                pa.float32(),
                mask=~np.concatenate([np.zeros(len(pred_hit), dtype=bool), gt_hit]),
            ),
        }

    @staticmethod
    def _error_columns(
        threshold: float, outcome: BoxMatches, pred: _FlatBoxes, gt: _FlatBoxes
    ) -> dict[str, pa.Array]:
        """The errors of the true positives of one class at one threshold, null on any other row."""
        hit = np.concatenate([outcome.pred_match >= 0, np.zeros(len(outcome.gt_match), dtype=bool)])
        pairs = np.flatnonzero(outcome.pred_match >= 0)
        errors = match_errors(pred.boxes[pairs], gt.boxes[outcome.pred_match[pairs]])
        columns = {}
        for name, values in zip(MatchErrors._fields, errors, strict=True):
            column = np.zeros(len(hit))
            column[hit] = values
            columns[DetectionMatchesTable.error_column(name, threshold)] = pa.array(
                column, mask=~hit
            )
        return columns

    @staticmethod
    def _matched_labels(outcome: BoxMatches, pred: _FlatBoxes, gt: _FlatBoxes) -> pa.Array:
        """Class of the box on the other side of every match, null without one."""
        labels = np.zeros(len(outcome.pred_match) + len(outcome.gt_match), dtype=np.int64)
        matches = np.concatenate([outcome.pred_match, outcome.gt_match])
        is_pred = np.arange(len(matches)) < len(outcome.pred_match)
        for rows, other in ((is_pred, gt), (~is_pred, pred)):
            hit = rows & (matches >= 0)
            labels[hit] = other.labels[matches[hit]]
        return pa.array(labels, pa.int32(), mask=matches < 0)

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
