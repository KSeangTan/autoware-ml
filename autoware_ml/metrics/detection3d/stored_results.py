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

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from autoware_ml.metrics.detection3d.matching import (
    BoxCountsByLabel,
    DetectionResults,
    ap_metrics,
)
from autoware_ml.metrics.detection3d.structures import ApMetrics, ScoredMatches
from autoware_ml.metrics.results.reader import MatchBucket, ResultReader
from autoware_ml.metrics.results.schemas import BoxKind, MatchStatus, status_column


class StoredDetectionResults(DetectionResults):
    """The results of one slice and range window, read from the files one class at a time.

    Only the summary of a class stays in memory, so the memory of rank 0 does not grow with the
    number of classes, windows and slices.

    Predictions of equal score are ordered by frame and then by their row in the frame. The
    metrics therefore do not depend on how the frames were spread over the ranks.
    """

    def __init__(
        self, reader: ResultReader, bucket: MatchBucket, class_names: tuple[str, ...] | None
    ) -> None:
        """Point at a bucket, nothing is read yet.

        Args:
            reader: Reader of the result files.
            bucket: Suite, slice and range window.
            class_names: Class names in label order, or ``None``.
        """
        self.class_names = class_names
        self._reader = reader
        self._bucket = bucket
        self._counts: BoxCountsByLabel | None = None
        self._ap_metrics: dict[tuple[int, float], ApMetrics] = {}

    @property
    def num_frames(self) -> int:
        """Frames of the slice, the ones without a box included."""
        bucket = self._bucket
        return self._reader.num_scored_frames(
            covered_slice_key(bucket.suite, bucket.slice_name) if bucket.slice_name else None
        )

    def box_counts(self) -> BoxCountsByLabel:
        """Count the boxes of every label, memoized.

        Returns:
            The ground truth and the predicted boxes per label.
        """
        if self._counts is None:
            counts = BoxCountsByLabel(Counter(), Counter())
            for label in self._reader.labels(self._bucket):
                rows = self._reader.read_matches(self._bucket, label, ["kind"])
                num_gt = _count(rows["kind"], BoxKind.GROUND_TRUTH)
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
        status_name = status_column(threshold)
        rows = self._reader.read_matches(
            self._bucket, label, ["kind", "pred_id", "score", status_name]
        )
        num_gt = _count(rows["kind"], BoxKind.GROUND_TRUTH)
        status = _as_text(rows[status_name])
        is_tp = pc.equal(status, MatchStatus.TRUE_POSITIVE.value)
        is_fp = pc.equal(status, MatchStatus.FALSE_POSITIVE.value)
        counted = rows.append_column("is_tp", is_tp).filter(pc.or_(is_tp, is_fp))
        scores = counted["score"].to_numpy().astype(np.float64)
        order = np.lexsort((counted["pred_id"].to_numpy(), counted["frame_id"].to_numpy(), -scores))
        true_positive = counted["is_tp"].to_numpy().astype(bool)[order]
        return ScoredMatches(
            total_gt=num_gt,
            scores=scores[order],
            true_positive=true_positive,
            false_positive=~true_positive,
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


def covered_slice_key(suite: str, slice_name: str) -> str:
    """Name of a filtered slice in the ``covered_slices`` column of the ``frames`` table.

    Args:
        suite: Log prefix of the suite.
        slice_name: Name of the filter.

    Returns:
        The name.
    """
    return f"{suite}/{slice_name}"


def _as_text(column: pa.ChunkedArray) -> pa.ChunkedArray:
    return column.cast(pa.string())


def _count(column: pa.ChunkedArray, value: BoxKind) -> int:
    return int(pc.sum(pc.equal(_as_text(column), value.value)).as_py() or 0)
