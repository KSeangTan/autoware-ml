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

"""Helpers of the tests that run or observe the point metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.segmentation3d.point_results import PointMetric, PointStats, PointTotals
from autoware_ml.metrics.segmentation3d.points import FramePoints, PointTaxonomy


def evaluate_points(
    metric: PointMetric, frames: Sequence[FramePoints], class_names: tuple[str, ...]
) -> MetricReport:
    """Count some frames with one metric and report them.

    Args:
        metric: The metric.
        frames: The frames.
        class_names: Names of the classes, the ignore index is -1.

    Returns:
        The report of the metric.
    """
    totals = PointTotals(PointTaxonomy(len(class_names), -1, class_names), [metric])
    for frame_id, frame in enumerate(frames):
        totals.add(
            {name: metric.count(frame, totals.taxonomy) for name in totals.metrics}, frame_id
        )
    return metric.evaluate(totals, EvalStage.TEST)


@dataclass(frozen=True)
class SeenFrames(PointStats):
    """Frames a metric was handed.

    Attributes:
        frames: Their number.
    """

    frames: float


class RecordPoints(PointMetric[SeenFrames]):
    """A metric that keeps the frames it is handed and reports nothing.

    A suite hands it a frame once per range window, the unclipped one first.

    Attributes:
        frames: The frames.
    """

    stats_type = SeenFrames

    def __init__(self, **kwargs) -> None:
        """Start without a frame.

        Args:
            **kwargs: Forwarded to :class:`PointMetric`.
        """
        super().__init__(**kwargs)
        self.frames: list[FramePoints] = []

    def zero(self, taxonomy: PointTaxonomy) -> SeenFrames:
        """Nothing seen, without recording an empty frame."""
        return SeenFrames(0.0)

    def count(self, frame: FramePoints, taxonomy: PointTaxonomy) -> SeenFrames:
        """Keep the frame."""
        self.frames.append(frame)
        return SeenFrames(1.0)

    def report(self, stats: SeenFrames, taxonomy: PointTaxonomy) -> MetricReport:
        """Report nothing."""
        return MetricReport()
