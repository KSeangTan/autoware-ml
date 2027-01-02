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

"""What the point metrics count in a frame, and its sums over the frames of a split."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Generic, Self, TypeVar

import numpy as np
from jaxtyping import Float64

from autoware_ml.metrics.base import EvalStage, Metric
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.points import FramePoints, PointTaxonomy


@dataclass(frozen=True)
class PointStats:
    """What one metric counts, in numbers that add up over frames and ranks.

    A metric derives its own class. Every field is a number or an array of float64, which holds a
    count of points exactly.
    """

    def __add__(self, other: Self) -> Self:
        """Add the sums of other frames."""
        mine, others = self.to_arrays(), other.to_arrays()
        return self.from_arrays({name: mine[name] + others[name] for name in mine})

    def to_arrays(self) -> dict[str, Float64[np.ndarray, "..."]]:
        """The fields by name, a single number as an array without dimensions."""
        return {
            field.name: np.asarray(getattr(self, field.name), dtype=np.float64)
            for field in fields(self)
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, Float64[np.ndarray, "..."]]) -> Self:
        """The sums of some fields by name.

        Args:
            arrays: Array of every field, as :meth:`to_arrays` gives them.

        Returns:
            The sums.
        """
        # An empty index turns an array without dimensions into its number
        kwargs = {field.name: arrays[field.name][()] for field in fields(cls)}
        return cls(**kwargs)


StatsT = TypeVar("StatsT", bound=PointStats)


class PointResults(ABC):
    """Sums of the point metrics in one slice and range window.

    Attributes:
        taxonomy: Classes of the points.
        metrics: The point metrics of the slice by name. A metric has the name of its class, a
            second one of the same class a number behind it, so every rank names it alike.
    """

    def __init__(self, taxonomy: PointTaxonomy, metrics: Iterable[Metric]) -> None:
        """Name the metrics.

        Args:
            taxonomy: Classes of the points.
            metrics: Metrics of the slice, in the order of the suite.
        """
        self.taxonomy = taxonomy
        self.metrics: dict[str, PointMetric] = {}
        for metric in metrics:
            if isinstance(metric, PointMetric):
                name = type(metric).__name__
                count = sum(type(known) is type(metric) for known in self.metrics.values())
                self.metrics[f"{name}_{count + 1}" if count else name] = metric

    def _name_of(self, metric: PointMetric) -> str:
        """Name of a metric of the slice.

        Raises:
            ValueError: If the slice was not counted for the metric.
        """
        for name, known in self.metrics.items():
            if known is metric:
                return name
        raise ValueError(
            f"No frame was counted for {type(metric).__name__}. Bind the stage a suite reports "
            "before its first update, the points are not kept."
        )

    @property
    @abstractmethod
    def num_frames(self) -> int:
        """Frames of the slice, the ones without a point included."""

    @abstractmethod
    def stats_of(self, metric: PointMetric[StatsT]) -> StatsT:
        """What a metric counted over the frames.

        Args:
            metric: The metric.

        Returns:
            The sums, zero when the slice holds no frame.
        """


class PointMetric(Metric[PointResults], Generic[StatsT]):
    """A metric that reads the points of one frame at a time and keeps only sums.

    The suite calls :meth:`count` for every frame as it is evaluated and frees the points, so
    neither the memory nor the result files hold them. The call can run in a worker process on a
    copy of the metric, so the metric has to be picklable and keeps nothing from one frame to the
    next.
    :meth:`report` turns the sums over all frames into values.
    """

    # Class of what the metric counts
    stats_type: type[StatsT]

    @abstractmethod
    def count(self, frame: FramePoints, taxonomy: PointTaxonomy) -> StatsT:
        """Count one frame.

        Args:
            frame: The points of the frame in one slice and range window, possibly none.
            taxonomy: Classes of the points.

        Returns:
            What the frame adds to the sums.
        """

    @abstractmethod
    def report(self, stats: StatsT, taxonomy: PointTaxonomy) -> MetricReport:
        """Turn the sums over all frames into the values of the metric.

        Args:
            stats: The sums.
            taxonomy: Classes of the points.

        Returns:
            This metric's report.
        """

    def evaluate(self, state: PointResults, stage: EvalStage) -> MetricReport:
        """Report the sums of one slice and range window.

        Args:
            state: Sums of the metrics.
            stage: Evaluation stage being reported.

        Returns:
            This metric's report.
        """
        return self.report(state.stats_of(self), state.taxonomy)

    def zero(self, taxonomy: PointTaxonomy) -> StatsT:
        """The sums over no frame."""
        return self.count(FramePoints.empty(), taxonomy)


class PointTotals(PointResults):
    """Sums of the frames one rank evaluated, for the metrics of one slice and range window.

    The last frame is kept apart from the ones before it, see
    :class:`~autoware_ml.metrics.segmentation3d.schemas.SegmentationStatsTable`.

    Attributes:
        last_frame_id: Index of the last frame in its split, ``None`` without one.
    """

    def __init__(self, taxonomy: PointTaxonomy, metrics: Iterable[Metric]) -> None:
        """Start without a frame.

        Args:
            taxonomy: Classes of the points.
            metrics: Metrics of the slice.
        """
        super().__init__(taxonomy, metrics)
        self.last_frame_id: int | None = None
        self._num_frames = 0
        self._last = {name: metric.zero(taxonomy) for name, metric in self.metrics.items()}
        self._before_last = dict(self._last)

    def add(self, stats: Mapping[str, PointStats], frame_id: int | None) -> None:
        """Add one frame.

        Args:
            stats: What every metric of :attr:`metrics` counted in the frame, by name.
            frame_id: Index of the frame in its split, or ``None``.
        """
        for name in self.metrics:
            self._before_last[name] += self._last[name]
            self._last[name] = stats[name]
        self.last_frame_id = frame_id
        self._num_frames += 1

    @property
    def num_frames(self) -> int:
        """Frames counted so far."""
        return self._num_frames

    def stats_of(self, metric: PointMetric[StatsT]) -> StatsT:
        """What a metric counted over the frames, see :meth:`PointResults.stats_of`."""
        name = self._name_of(metric)
        return self._before_last[name] + self._last[name]

    def parts(self) -> Sequence[tuple[int | None, Mapping[str, PointStats]]]:
        """The sums as the result files hold them.

        Returns:
            The sums of the frames before the last one under ``None``, then those of the last frame
            under its index. Nothing without a frame.
        """
        if not self._num_frames:
            return ()
        return ((None, self._before_last), (self.last_frame_id, self._last))
