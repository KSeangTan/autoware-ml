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

"""Count of the points of one frame in every slice and range window."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float

from autoware_ml.metrics.base import MetricRange
from autoware_ml.metrics.results.workers import EvaluationTask
from autoware_ml.metrics.segmentation3d.point_results import PointMetric, PointStats
from autoware_ml.metrics.segmentation3d.points import FramePoints, PointTaxonomy


@dataclass(frozen=True)
class PointSelection:
    """Points and boxes of a frame that one set of metrics counts.

    Attributes:
        view: View of the labels, a key of :attr:`PointCountTask.points`.
        taxonomy: Classes of the view.
        metrics: The metrics by name.
        metric_range: Radial window, ``None`` for no clipping.
        points: Mask of the points the filter of the slice keeps, ``None`` for the whole scene.
        boxes: Mask of the boxes the filter of the slice keeps, ``None`` for the whole scene.
    """

    view: str
    taxonomy: PointTaxonomy
    metrics: Mapping[str, PointMetric]
    metric_range: MetricRange | None
    points: Bool[np.ndarray, " num_points"] | None
    boxes: Bool[np.ndarray, " num_gt_boxes"] | None


@dataclass(frozen=True)
class PointCountTask(EvaluationTask[Sequence[Mapping[str, PointStats]]]):
    """Runs the point metrics on one frame.

    Attributes:
        points: The points of the frame by view. The views differ in the labels and the
            uncertainty, not in the coordinates and the boxes.
        selections: What to count.
    """

    points: Mapping[str, FramePoints]
    selections: Sequence[PointSelection]

    def run(self) -> Sequence[Mapping[str, PointStats]]:
        """Count the points.

        Returns:
            What every metric of a selection counted, in the order of the selections.
        """
        frame = next(iter(self.points.values()))
        in_range = {
            metric_range: (
                self._range_mask(frame.coord[:, :2], metric_range),
                self._range_mask(frame.gt_boxes[:, :2], metric_range),
            )
            for metric_range in {selection.metric_range for selection in self.selections}
        }
        counted = []
        for selection in self.selections:
            points, boxes = in_range[selection.metric_range]
            if selection.points is not None:
                points = points & selection.points
            if selection.boxes is not None:
                boxes = boxes & selection.boxes
            selected = self.points[selection.view].select(points, boxes)
            counted.append(
                {
                    name: metric.count(selected, selection.taxonomy)
                    for name, metric in selection.metrics.items()
                }
            )
        return counted

    @staticmethod
    def _range_mask(
        xy: Float[np.ndarray, "num_rows 2"], metric_range: MetricRange | None
    ) -> Bool[np.ndarray, " num_rows"]:
        if metric_range is None:
            return np.ones(len(xy), dtype=bool)
        distance = np.linalg.norm(xy, axis=1)
        keep = distance >= metric_range.min_distance
        if metric_range.max_distance is not None:
            keep &= distance < metric_range.max_distance
        return keep
