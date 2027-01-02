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

"""Detection results read from the result files of every rank."""

from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from jaxtyping import Bool, Float64, Int64

from autoware_ml.metrics.detection3d.matching import (
    BoxCountsByLabel,
    DetectionResults,
    ap_metrics,
    curve_metrics,
    match_curve,
)
from autoware_ml.metrics.detection3d.schemas import BoxKind, DetectionMatchesTable
from autoware_ml.metrics.detection3d.structures import (
    ApMetrics,
    BoxTtc,
    ClassAgnosticMatches,
    CurveMetrics,
    MatchCurve,
    MatchErrors,
    ScoredMatches,
)
from autoware_ml.metrics.results.reader import MatchBucket, ResultReader
from autoware_ml.metrics.results.schemas import MatchStatus
from autoware_ml.types.metrics import MatchCost


class _Predictions(NamedTuple):
    """Predictions of one class in the order of the match curves.

    Attributes:
        rows: Row of every prediction among the rows of the class.
        scores: Confidence of every prediction, descending.
        num_gt: Ground truth boxes of the class.
    """

    rows: Int64[np.ndarray, " num_predictions"]
    scores: Float64[np.ndarray, " num_predictions"]
    num_gt: int


class StoredDetectionResults(DetectionResults):
    """The results of one slice and range window, read from the files one class at a time.

    The curves stay in memory for the metrics of this slice and window, and go with the object, so
    the memory of rank 0 does not grow with the number of windows and slices.

    Predictions of equal score are ordered by frame and then by their row in the frame. The
    metrics therefore do not depend on how the frames were spread over the ranks.
    """

    def __init__(
        self,
        reader: ResultReader,
        bucket: MatchBucket,
        covered_slice: str | None,
        class_names: tuple[str, ...] | None,
        match_cost: MatchCost,
    ) -> None:
        """Point at a bucket, nothing is read yet.

        Args:
            reader: Reader of the result files.
            bucket: Suite, slice and range window.
            covered_slice: Name of the slice in the ``frames`` table, ``None`` for the whole scene.
            class_names: Class names in label order, or ``None``.
            match_cost: Cost the matching within the classes paired boxes by.
        """
        self.class_names = class_names
        self.match_cost = match_cost
        self._reader = reader
        self._bucket = bucket
        self._covered_slice = covered_slice
        self._counts: BoxCountsByLabel | None = None
        self._predictions: dict[int, _Predictions] = {}
        self._ap_metrics: dict[tuple[int, float], ApMetrics] = {}
        self._curves: dict[tuple[int, float], MatchCurve] = {}
        self._curve_metrics: dict[tuple[int, float], CurveMetrics] = {}

    @property
    def num_frames(self) -> int:
        """Frames of the slice, the ones without a box included."""
        return self._reader.num_scored_frames(self._covered_slice)

    @property
    def num_ttc_frames(self) -> int:
        """Frames of the slice whose scene has the map the time-to-collision needs."""
        return self._reader.num_scored_frames(self._covered_slice, ttc_suite=self._bucket.suite)

    def box_counts(self) -> BoxCountsByLabel:
        """Count the boxes of every label, memoized.

        Returns:
            The ground truth and the predicted boxes per label.
        """
        if self._counts is None:
            counts = BoxCountsByLabel(Counter(), Counter())
            for label in self._reader.labels(self._bucket):
                rows = self._reader.read_matches(self._bucket, label, ["kind"])
                num_gt = int(self._equals(rows["kind"], BoxKind.GROUND_TRUTH).sum())
                counts.gt[label] = num_gt
                counts.pred[label] = rows.num_rows - num_gt
            self._counts = counts
        return self._counts

    def labels(self, full: bool) -> list[int]:
        """Class labels to report.

        Args:
            full: Report every configured class when true, otherwise only
                classes that actually have ground truth.

        Returns:
            The class indices to report.
        """
        if full and self.class_names is not None:
            return list(range(len(self.class_names)))
        return sorted(label for label, count in self.box_counts().gt.items() if count)

    def scored_matches(self, label: int, threshold: float) -> ScoredMatches:
        """The score-ordered matches of a class at a threshold.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The matches, without the predictions on ignored boxes.
        """
        curve = self._curves.get((label, float(threshold)))
        if curve is not None:
            return curve
        predictions = self._predictions_of(label)
        is_tp, counted = self._outcome(label, threshold)
        return ScoredMatches(
            total_gt=predictions.num_gt,
            scores=predictions.scores[counted],
            true_positive=is_tp[counted],
            false_positive=~is_tp[counted],
        )

    def match_curve(self, label: int, threshold: float) -> MatchCurve:
        """The matches of a class at a threshold with their errors, memoized.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The match curve.
        """
        key = (label, float(threshold))
        if key not in self._curves:
            predictions = self._predictions_of(label)
            is_tp, counted = self._outcome(label, threshold)
            names = [
                DetectionMatchesTable.error_column(error, threshold)
                for error in MatchErrors._fields
            ]
            rows = self._reader.read_matches(self._bucket, label, names)
            order = predictions.rows[counted]
            self._curves[key] = match_curve(
                predictions.num_gt,
                predictions.scores[counted],
                is_tp[counted],
                MatchErrors._make(self._floats(rows[name])[order] for name in names),
            )
        return self._curves[key]

    def curve_metrics(self, label: int, threshold: float) -> CurveMetrics:
        """AP, APH and F1 summary of a class at a threshold, memoized.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The summary.
        """
        key = (label, float(threshold))
        if key not in self._curve_metrics:
            self._curve_metrics[key] = curve_metrics(self.match_curve(label, threshold))
        return self._curve_metrics[key]

    def _predictions_of(self, label: int) -> _Predictions:
        """The predictions of a class in score order, memoized for every threshold."""
        if label not in self._predictions:
            rows = self._reader.read_matches(self._bucket, label, ["kind", "pred_id", "score"])
            is_pred = self._equals(rows["kind"], BoxKind.PREDICTION)
            positions = np.flatnonzero(is_pred)
            pred = rows.filter(pa.array(is_pred))
            scores = pred["score"].to_numpy().astype(np.float64)
            order = np.lexsort((pred["pred_id"].to_numpy(), pred["frame_id"].to_numpy(), -scores))
            self._predictions[label] = _Predictions(
                positions[order], scores[order], rows.num_rows - len(positions)
            )
        return self._predictions[label]

    def _outcome(
        self, label: int, threshold: float
    ) -> tuple[Bool[np.ndarray, " num_predictions"], Bool[np.ndarray, " num_predictions"]]:
        """Which predictions are true positives and which count at all, in score order."""
        name = DetectionMatchesTable.status_column(threshold)
        status = self._reader.read_matches(self._bucket, label, [name])[name]
        order = self._predictions_of(label).rows
        is_tp = self._equals(status, MatchStatus.TRUE_POSITIVE)[order]
        return is_tp, is_tp | self._equals(status, MatchStatus.FALSE_POSITIVE)[order]

    def match_ttc(self, label: int, threshold: float) -> Float64[np.ndarray, " num_predictions"]:
        """Time-to-collision behind every prediction of :meth:`scored_matches`.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            Seconds to the collision of the matched ground truth box of a true positive, and of
            the prediction itself for a false positive.
        """
        id_name = DetectionMatchesTable.matched_id_column(threshold)
        rows = self._reader.read_matches(self._bucket, label, ["kind", "gt_id", id_name, "ttc"])
        is_tp, counted = self._outcome(label, threshold)
        order = self._predictions_of(label).rows
        ttc = self._floats(rows["ttc"])
        # A ground truth box is named by its frame and its row in the frame
        frame_ids = rows["frame_id"].to_numpy()
        gt_ids, matched_ids = (self._integers(rows[name]) for name in ("gt_id", id_name))
        stride = max(gt_ids.max(initial=0), matched_ids.max(initial=0)) + 1
        gt_rows = np.flatnonzero(self._equals(rows["kind"], BoxKind.GROUND_TRUTH))
        gt_keys = frame_ids[gt_rows] * stride + gt_ids[gt_rows]
        by_key = np.argsort(gt_keys)
        hits = order[is_tp]
        found = np.searchsorted(gt_keys[by_key], frame_ids[hits] * stride + matched_ids[hits])
        result = ttc[order]
        result[is_tp] = ttc[gt_rows[by_key[found]]]
        return result[counted]

    def box_ttc(self, label: int) -> BoxTtc:
        """Time-to-collision of every box of a class.

        Args:
            label: Class label.

        Returns:
            The time-to-collision, in the order of :meth:`class_agnostic_matches`.
        """
        rows = self._reader.read_matches(self._bucket, label, ["kind", "ttc"])
        is_pred = self._equals(rows["kind"], BoxKind.PREDICTION)
        ttc = self._floats(rows["ttc"])
        return BoxTtc(ttc[is_pred], ttc[~is_pred])

    def class_agnostic_matches(self, label: int, threshold: float) -> ClassAgnosticMatches:
        """Outcome of the boxes of a class when the matching ignores the classes.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The outcome of every prediction and ground truth box of the class.
        """
        status = DetectionMatchesTable.class_agnostic_column(
            DetectionMatchesTable.status_column(threshold)
        )
        matched_score = DetectionMatchesTable.class_agnostic_column(
            DetectionMatchesTable.matched_score_column(threshold)
        )
        matched_label = DetectionMatchesTable.matched_label_column(threshold)
        rows = self._reader.read_matches(
            self._bucket, label, ["kind", "score", status, matched_score, matched_label]
        )
        is_pred = self._equals(rows["kind"], BoxKind.PREDICTION)
        return ClassAgnosticMatches(
            self._floats(rows["score"])[is_pred],
            self._equals(rows[status], MatchStatus.FALSE_POSITIVE)[is_pred],
            self._floats(rows[matched_score])[~is_pred],
            self._integers(rows[matched_label])[~is_pred],
        )

    def ap_metrics(self, label: int, threshold: float) -> ApMetrics:
        """AP and F1 summary of a class at a threshold, memoized.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The summary.
        """
        key = (label, float(threshold))
        if key not in self._ap_metrics:
            self._ap_metrics[key] = ap_metrics(self.scored_matches(label, threshold))
        return self._ap_metrics[key]

    @staticmethod
    def _equals(column: pa.ChunkedArray, value: Enum) -> Bool[np.ndarray, " num_rows"]:
        """Which rows of a text column hold a value."""
        return pc.fill_null(pc.equal(column.cast(pa.string()), value.value), False).to_numpy()

    @staticmethod
    def _floats(column: pa.ChunkedArray) -> Float64[np.ndarray, " num_rows"]:
        """A column of numbers, NaN for null."""
        return column.to_numpy().astype(np.float64)

    @staticmethod
    def _integers(column: pa.ChunkedArray) -> Int64[np.ndarray, " num_rows"]:
        """A column of ids, -1 for null."""
        return pc.fill_null(column, -1).to_numpy().astype(np.int64)
