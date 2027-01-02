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

"""Segmentation results read from the result files of every rank."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Float64, Int64

from autoware_ml.metrics.base import Metric
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.segmentation3d.point_results import (
    PointMetric,
    PointResults,
    StatsT,
)
from autoware_ml.metrics.segmentation3d.points import PointTaxonomy


class StoredConfusions:
    """Confusion matrices of a suite over the frames of every rank."""

    def __init__(self, reader: ResultReader, suite: str, num_classes: int) -> None:
        """Add up the matrices of every slice and range window.

        Args:
            reader: Reader of the result files.
            suite: Log prefix of the suite.
            num_classes: Number of trained classes.
        """
        self._num_classes = num_classes
        self._confusions: dict[tuple[str, str], Int64[np.ndarray, "num_classes num_classes"]] = {}
        for row in reader.read_segmentation_counts(suite).to_pylist():
            confusion = self._confusions.setdefault(
                (row["slice"], row["window"]), np.zeros((num_classes, num_classes), np.int64)
            )
            confusion[row["gt_label"], row["pred_label"]] += row["num_points"]

    def confusion(
        self, slice_name: str, window: str
    ) -> Int64[torch.Tensor, "num_classes num_classes"]:
        """The matrix of one slice and range window.

        Args:
            slice_name: Name of the filter, empty for the whole scene.
            window: Suffix of the range window, empty for the unclipped one.

        Returns:
            Points per true and predicted class, zero when the slice holds no point.
        """
        confusion = self._confusions.get((slice_name, window))
        if confusion is None:
            return torch.zeros((self._num_classes, self._num_classes), dtype=torch.long)
        return torch.from_numpy(confusion.copy())


# View, slice and range window
_Bucket = tuple[str, str, str]


class StoredPointStats:
    """Sums of the point metrics of a suite over the frames of every rank."""

    def __init__(self, reader: ResultReader, suite: str) -> None:
        """Add up the sums of every rank.

        Args:
            reader: Reader of the result files.
            suite: Log prefix of the suite.
        """
        self._sums: dict[_Bucket, dict[str, dict[str, Float64[np.ndarray, "..."]]]] = {}
        table = reader.read_segmentation_stats(suite)
        # Arrow gives the values of one row as an array, without a Python object per number
        values = [row.values.to_numpy() for row in _rows(table["values"])]
        names = ("view", "slice", "window", "metric", "statistic", "shape")
        for row, flat in zip(table.select(names).to_pylist(), values, strict=True):
            bucket = (row["view"], row["slice"], row["window"])
            statistics = self._sums.setdefault(bucket, {}).setdefault(row["metric"], {})
            value = flat.reshape(row["shape"])
            known = statistics.get(row["statistic"])
            statistics[row["statistic"]] = value if known is None else known + value

    def metrics_of(
        self, view: str, slice_name: str, window: str
    ) -> Mapping[str, Mapping[str, Float64[np.ndarray, "..."]]]:
        """The sums of one slice and range window.

        Args:
            view: ``grouped`` for the behaviour groups, empty for the trained classes.
            slice_name: Name of the filter, empty for the whole scene.
            window: Suffix of the range window, empty for the unclipped one.

        Returns:
            The sums by metric and statistic, empty when no rank has a frame of the slice.
        """
        return self._sums.get((view, slice_name, window), {})


def _rows(column: pa.ChunkedArray) -> Iterable[pa.ListScalar]:
    return (row for chunk in column.chunks for row in chunk)


class StoredPointResults(PointResults):
    """Sums of the point metrics in one slice and range window, over the frames of every rank."""

    def __init__(
        self,
        sums: Mapping[str, Mapping[str, Float64[np.ndarray, "..."]]],
        taxonomy: PointTaxonomy,
        metrics: Iterable[Metric],
        num_frames: int,
    ) -> None:
        """Keep the sums of the slice and window.

        Args:
            sums: The sums by metric and statistic.
            taxonomy: Classes of the points.
            metrics: Metrics of the slice, in the order of the suite.
            num_frames: Frames of the slice.
        """
        super().__init__(taxonomy, metrics)
        self._sums = sums
        self._num_frames = num_frames

    @property
    def num_frames(self) -> int:
        """Frames of the slice, the ones without a point included."""
        return self._num_frames

    def stats_of(self, metric: PointMetric[StatsT]) -> StatsT:
        """What a metric counted over the frames.

        Args:
            metric: The metric.

        Returns:
            The sums, zero when the slice holds no frame.

        Raises:
            ValueError: If the slice holds frames, but the files no sums of the metric.
        """
        name = self._name_of(metric)
        if name in self._sums:
            return metric.stats_type.from_arrays(self._sums[name])
        if self._num_frames:
            raise ValueError(
                f"The result files hold no sums of {name} for a slice of {self._num_frames} frames."
            )
        return metric.zero(self.taxonomy)
