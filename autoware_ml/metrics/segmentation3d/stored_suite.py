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

"""What the 3D segmentation suites share: their classes and the frames they score."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from autoware_ml.metrics.base import Metric, StateT
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.eval_output import EvalOutput, Segmentation3DEvalFrame
from autoware_ml.metrics.results.suite import StoredResultSuite
from autoware_ml.metrics.segmentation3d.points import PointTaxonomy


class StoredSegmentationSuite(StoredResultSuite[StateT]):
    """A segmentation suite that goes through the result files.

    Attributes:
        num_classes: Number of trained classes.
        ignore_index: Target label excluded from every metric.
        class_names: Names of the trained classes in label order, or ``None``.
        taxonomy: The trained classes.
    """

    def __init__(
        self,
        components: list[Metric[StateT]],
        num_classes: int,
        ignore_index: int = -1,
        class_names: tuple[str, ...] | None = None,
        class_table: Segmentation3DClassTable | None = None,
        **kwargs: Any,
    ) -> None:
        """Check the classes.

        Args:
            components: Injected metrics, as in :class:`MetricSuite`.
            num_classes: Number of trained classes.
            ignore_index: Target label excluded from every metric.
            class_names: Ordered class names of length ``num_classes`` for metric keys, or
                ``None``.
            class_table: Behaviour groups of the classes of ``class_names``, or ``None``.
            **kwargs: Forwarded to :class:`MetricSuite`.
        """
        super().__init__(components=components, **kwargs)
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names = tuple(class_names) if class_names is not None else None
        if self.class_names is not None and len(self.class_names) != self.num_classes:
            # Too few names would mix named and class_{index} keys in one report.
            raise ValueError(
                f"class_names names {len(self.class_names)} classes, num_classes is "
                f"{self.num_classes}."
            )
        if class_table is not None:
            class_table.check_class_names(self.class_names)
        self.taxonomy = PointTaxonomy(self.num_classes, self.ignore_index, self.class_names)

    def _scored_frames(self, eval_output: EvalOutput) -> Sequence[Segmentation3DEvalFrame]:
        """The frames of a batch the metrics count.

        Args:
            eval_output: The eval output of the batch.

        Returns:
            The frames.

        Raises:
            ValueError: If the batch carries no segmentation frames.
        """
        if eval_output.segmentation3d is None:
            raise ValueError(
                f"{type(self).__name__} needs the segmentation3d frames, the eval output "
                "carries none."
            )
        return [frame for frame in eval_output.segmentation3d.frames if frame.scored]
