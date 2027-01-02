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

"""The 3D semantic segmentation confusion-matrix suite: a task state-engine.

``Segmentation3DConfusionMatrixMetricSuite`` accumulates one fixed-size confusion
matrix per (filter, range) bucket in a single stacked ``(F+1, R+1, C, C)``
``"sum"`` state, where slice ``[0, 0]`` is whole-scene, filter slices 1..F are the
configured evaluation filters (region / corridor / collision) and range slices 1..R the
radial windows, so memory never grows with the dataset and torchmetrics sums the
matrices across ranks exactly. The frame count comes from the base suite's counters.
Per-point filter membership is resolved at ``update`` from each segmentation frame's
metadata (where the ego pose lives), which is what lets a bounded matrix support the
filter axis at all. It knows nothing about which metrics run: it hands each a ``ConfusionState``.

When every metric of the stage reads the result files, each rank writes the matrix of every frame
it evaluated, and rank 0 adds them up. The rows name their frame, so a frame the sampler gave to two
ranks counts once and the files hold the scores of every scene.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Int64

from autoware_ml.metrics.base import (
    IDENTITY,
    Metric,
    MetricFilter,
    MetricRange,
    range_suffix,
)
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.class_groups import fold_confusion
from autoware_ml.metrics.eval_output import EvalOutput, MetricRequirements
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.schemas import ResultTable
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.metrics.segmentation3d.confusion import ConfusionState
from autoware_ml.metrics.segmentation3d.schemas import SegmentationCountsTable
from autoware_ml.metrics.segmentation3d.stored_results import StoredConfusions
from autoware_ml.metrics.segmentation3d.stored_suite import StoredSegmentationSuite


class _FrameCells(NamedTuple):
    """Cells of the stacked matrices that hold a point of one frame.

    Attributes:
        frame_id: Index of the frame in its split.
        cells: Flat index of every cell in the stacked matrices.
        num_points: Points in every cell.
    """

    frame_id: int
    cells: Int64[np.ndarray, " num_cells"]
    num_points: Int64[np.ndarray, " num_cells"]


class Segmentation3DConfusionMatrixMetricSuite(StoredSegmentationSuite[ConfusionState]):
    """Confusion-matrix segmentation suite over (filter, range) buckets."""

    prefix = "seg3d"

    def __init__(
        self,
        components: list[Metric[ConfusionState]],
        num_classes: int,
        ignore_index: int = -1,
        class_names: tuple[str, ...] | None = None,
        ranges: tuple[MetricRange, ...] = (),
        class_table: Segmentation3DClassTable | None = None,
        grouped: bool = False,
        **kwargs: Any,
    ) -> None:
        """Register the stacked confusion state for every (filter, range) bucket.

        Args:
            components: Injected confusion-reading metrics, as in :class:`MetricSuite`.
            num_classes: Number ``C`` of trained classes, the matrix is ``C x C``.
            ignore_index: Target label excluded from the accumulation.
            class_names: Ordered class names of length ``C`` for metric keys, or ``None``.
            ranges: Radial windows every key is also emitted for.
            class_table: Behaviour groups of the classes of ``class_names``.
            grouped: Whether the accumulated matrix is folded onto the behaviour groups of
                ``class_table`` at compute.
            **kwargs: Forwarded to :class:`MetricSuite`.
        """
        super().__init__(
            components=components,
            num_classes=num_classes,
            ignore_index=ignore_index,
            class_names=class_names,
            class_table=class_table,
            ranges=ranges,
            **kwargs,
        )
        if grouped and class_table is None:
            raise ValueError("grouped needs a class_table, it carries the behaviour groups.")
        self._group_lut, self._grouped_names = (
            (class_table.group_index, class_table.group_names) if grouped else (None, None)
        )

        # Distinct evaluation filters used by the components. Bucket 0 is the
        # unfiltered (whole-scene) slice, filter buckets follow in registration
        # order.
        self._register_component_filters()

        # One matrix per (filter, range) bucket. Accumulation always uses the
        # trained classes and the behaviour-group fold is a compute-time view, so
        # the synced state is identical with or without grouping.
        self.add_state(
            "confusion",
            default=torch.zeros(
                len(self._component_filters) + 1,
                len(self.ranges) + 1,
                num_classes,
                num_classes,
                dtype=torch.long,
            ),
            dist_reduce_fx="sum",
        )
        # Matrices of the frames of this rank. They only go to the result files, so they are no
        # synced state.
        self._frame_cells: list[_FrameCells] = []

    def reset(self) -> None:
        """Clear the accumulated matrices."""
        super().reset()
        self._frame_cells = []

    def requirements(self) -> MetricRequirements:
        """The segmentation frames, plus the frame metadata when a filter reads it.

        Returns:
            The requirements at this suite instance's stage.
        """
        return MetricRequirements(segmentation3d=True, frame_meta=self._filters_need_frame_meta())

    def _counts(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        indices = targets * self.num_classes + predictions
        counts = torch.bincount(indices, minlength=self.num_classes**2)
        return counts.reshape(self.num_classes, self.num_classes).long()

    def update(self, eval_output: EvalOutput) -> None:
        """Fold one batch of per-frame point predictions into the matrices.

        Args:
            eval_output: The typed eval output the model built for one batch.
        """
        active_filter_keys = self._stage_filter_keys()
        stores_results = self.stores_results
        for frame in self._scored_frames(eval_output):
            predictions = frame.pred.detach().reshape(-1)
            targets = frame.target.detach().reshape(-1)
            coord = frame.coord.detach().to(dtype=torch.float32)
            valid = (
                (targets != self.ignore_index)
                & (targets >= 0)
                & (targets < self.num_classes)
                & (predictions >= 0)
                & (predictions < self.num_classes)
            )
            targets = targets[valid].long()
            predictions = predictions[valid].long()
            coord = coord[valid]

            self._note_frame()
            counts = torch.zeros_like(self.confusion)
            self._accumulate(counts, 0, predictions, targets, coord)
            xyz = coord[:, :3]  # filters convert the dtype themselves
            # Copied to the host only for a filter that does not accept tensors, once.
            host_xyz = cache(lambda: xyz.cpu().numpy())
            for index, metric_filter in enumerate(self._component_filters):
                if metric_filter.cache_key not in active_filter_keys:
                    continue  # most region filters are test-only
                if not self._frame_available(index, metric_filter, frame.frame_meta):
                    continue  # scene without a lanelet map, excluded from this slice
                self._cover_frame(metric_filter, frame.frame_id)
                keep = self._keep_points(metric_filter, xyz, frame.frame_meta, host_xyz)
                self._accumulate(counts, index + 1, predictions[keep], targets[keep], coord[keep])
            self.confusion += counts
            if stores_results and frame.frame_id is not None:
                flat = counts.flatten()
                cells = torch.nonzero(flat).flatten()
                self._frame_cells.append(
                    _FrameCells(frame.frame_id, cells.cpu().numpy(), flat[cells].cpu().numpy())
                )

    def _accumulate(
        self,
        counts: torch.Tensor,
        filter_bucket: int,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        coord: torch.Tensor,
    ) -> None:
        """Add one frame's points to ``filter_bucket`` of ``counts``.

        Bucket 0 is the whole scene, bucket ``i + 1`` the i-th registered filter.
        The points go into the bucket's unranged matrix and into every range
        window they fall in.
        """
        device = counts.device
        counts[filter_bucket, 0] += self._counts(predictions, targets).to(device)
        if not self.ranges:
            return
        distance = torch.linalg.vector_norm(coord[:, :2], dim=1)
        for index, metric_range in enumerate(self.ranges):
            in_range = distance >= metric_range.min_distance
            if metric_range.max_distance is not None:
                in_range &= distance < metric_range.max_distance
            counts[filter_bucket, index + 1] += self._counts(
                predictions[in_range], targets[in_range]
            ).to(device)

    def state_for(
        self, metric_range: MetricRange | None, metric_filter: MetricFilter = IDENTITY
    ) -> ConfusionState:
        """Build the confusion state for the requested (filter, range) bucket.

        Args:
            metric_range: Radial window in meters, or ``None`` for no clipping.
            metric_filter: Spatial filter selecting the bucket's points.

        Returns:
            The confusion state for the bucket.
        """
        # Indexing the stacked state gives a view of it, so copy: an in-place edit of one
        # bucket's matrix must not reach the synced state.
        confusion = self.confusion[self._bucket(metric_range, metric_filter)].clone()
        return self._confusion_state(confusion, self.frame_count(metric_filter))

    def _bucket(
        self, metric_range: MetricRange | None, metric_filter: MetricFilter
    ) -> tuple[int, int]:
        """Position of a slice and range window in the stacked matrices."""
        index = self._filter_index(metric_filter)
        return (
            0 if index is None else index + 1,
            0 if metric_range is None else self.ranges.index(metric_range) + 1,
        )

    def _confusion_state(
        self, confusion: Int64[torch.Tensor, "num_classes num_classes"], num_frames: int
    ) -> ConfusionState:
        """The state of one matrix, on the behaviour groups in a grouped suite.

        Args:
            confusion: Points per trained class, true and predicted.
            num_frames: Frames of the slice.

        Returns:
            The state.
        """
        if self._group_lut is not None:
            num_grouped = len(self._grouped_names)
            return ConfusionState(
                confusion=fold_confusion(confusion, self._group_lut, num_grouped),
                class_names=self._grouped_names,
                num_classes=num_grouped,
                num_frames=num_frames,
            )
        return ConfusionState(
            confusion=confusion,
            class_names=self.class_names,
            num_classes=self.num_classes,
            num_frames=num_frames,
        )

    def result_tables(self, writes_boxes: bool) -> Sequence[ResultTable]:
        """Tables the suite writes, the recorder adds the points themselves.

        Args:
            writes_boxes: Unused, the counts are the only table of the suite.

        Returns:
            The table of the counts.
        """
        return [SegmentationCountsTable()]

    def compute_local(self, writer: ResultWriter, frames: FrameLog) -> None:
        """Write the matrices of every frame of this rank.

        Args:
            writer: Writer of the result files of this rank.
            frames: Frames this rank evaluated.
        """
        self._write_coverage(frames)
        if not self._frame_cells:
            return
        frame_ids = np.repeat(
            [frame.frame_id for frame in self._frame_cells],
            [len(frame.cells) for frame in self._frame_cells],
        )
        num_points = np.concatenate([frame.num_points for frame in self._frame_cells])
        filter_bucket, range_bucket, gt_labels, pred_labels = np.unravel_index(
            np.concatenate([frame.cells for frame in self._frame_cells]), self.confusion.shape
        )
        for metric_filter, _ in self._filter_groups(self.active_components()):
            for metric_range, suffix in self._stage_windows():
                bucket = self._bucket(metric_range, metric_filter)
                rows = np.flatnonzero((filter_bucket == bucket[0]) & (range_bucket == bucket[1]))
                name = pa.string()
                writer.write(
                    SegmentationCountsTable,
                    {
                        **frames.columns_of(frame_ids[rows].tolist()),
                        "suite": pa.repeat(pa.scalar(self.prefix, name), len(rows)),
                        "slice": pa.repeat(
                            pa.scalar(self._slice_name(metric_filter), name), len(rows)
                        ),
                        "window": pa.repeat(pa.scalar(suffix, name), len(rows)),
                        **self._label_columns("gt", gt_labels[rows]),
                        **self._label_columns("pred", pred_labels[rows]),
                        "num_points": pa.array(num_points[rows], pa.int64()),
                    },
                )

    def _label_columns(
        self, side: str, labels: Int64[np.ndarray, " num_rows"]
    ) -> dict[str, pa.Array]:
        """The trained classes of one side of the matrix, as their index and name."""
        indices = pa.array(labels, pa.int32())
        names = [self.taxonomy.class_token(index) for index in range(self.num_classes)]
        return {
            f"{side}_label": indices,
            f"{side}_class": pa.DictionaryArray.from_arrays(indices, pa.array(names, pa.string())),
        }

    def finalize(self, reader: ResultReader) -> MetricReport:
        """Compute the metrics from the counts of every rank.

        Args:
            reader: Reader of the result files.

        Returns:
            The suite's report.
        """
        self._log_stored_coverage(reader)
        stored = StoredConfusions(reader, self.prefix, self.num_classes)
        return self._compute_report(
            self.active_components(),
            lambda metric_range, metric_filter: self._confusion_state(
                stored.confusion(
                    self._slice_name(metric_filter),
                    "" if metric_range is None else range_suffix(metric_range),
                ),
                self._num_stored_frames(reader, metric_filter),
            ),
        )
