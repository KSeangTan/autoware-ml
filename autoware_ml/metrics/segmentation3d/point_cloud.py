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

"""Segmentation suite for the metrics that need the points themselves.

The confusion matrix is enough for IoU, accuracy and precision-recall, but not for the
driving-aware metrics: they need where the errors are (spatial clusters, neighbourhood
tolerance, points inside a detection box) and how confident the model was.

The suite hands every frame to the metrics as it is evaluated: the points with their predicted
and target labels, the probability of the reported prediction and the normalized entropy, plus the
frame's detection GT boxes. Each metric
(:class:`~autoware_ml.metrics.segmentation3d.point_results.PointMetric`) keeps sums only, so the
points are freed with the batch. Every rank writes its sums to the result files, and rank 0 turns
the sums of all ranks into values.

A grouped view folds the labels onto the behaviour taxonomy and reads its own uncertainty scalars,
reduced from the group-marginalized distribution, under a ``grouped/`` key prefix.

The metrics search neighbours in every frame, which makes them slow, so configs run them at test.
The worker processes of the evaluation can count the frames, several at a time.
Validation uses the confusion suite.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import copy
from functools import partial
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float, Float64, Int

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.metrics.base import (
    IDENTITY,
    EvalStage,
    Metric,
    MetricFilter,
    MetricRange,
    range_suffix,
)
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.class_groups import fold_labels, fold_labels_tensor
from autoware_ml.metrics.eval_output import (
    MIN_BOX_PARAMS,
    EvalOutput,
    MetricRequirements,
    Segmentation3DEvalFrame,
)
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.schemas import ResultTable
from autoware_ml.metrics.results.workers import EvaluationWorkers
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.metrics.segmentation3d.point_count import PointCountTask, PointSelection
from autoware_ml.metrics.segmentation3d.point_results import (
    PointMetric,
    PointResults,
    PointStats,
    PointTotals,
)
from autoware_ml.metrics.segmentation3d.points import FramePoints, PointTaxonomy
from autoware_ml.metrics.segmentation3d.schemas import SegmentationStatsTable
from autoware_ml.metrics.segmentation3d.stored_results import StoredPointResults, StoredPointStats
from autoware_ml.metrics.segmentation3d.stored_suite import StoredSegmentationSuite

# View of the behaviour groups, the trained classes have an empty one
_GROUPED_VIEW = "grouped"


def _reduce_scores(
    scores: Float[torch.Tensor, "num_points num_classes"], pred: Int[torch.Tensor, " num_points"]
) -> tuple[Float[torch.Tensor, " num_points"], Float[torch.Tensor, " num_points"]]:
    """Per-point confidence and normalized entropy, on the device of the scores.

    Args:
        scores: ``(N, C)`` softmax probabilities per point. Logits would read as
            probabilities here and both outputs would be wrong, so ``update``
            rejects rows that do not sum to one.
        pred: ``(N,)`` reported class per point, indexing the score columns.

    Returns:
        The probability the distribution gives the reported class, and the
        entropy normalized by ``log`` of the distribution's width.
    """
    probs = scores.clamp(1e-12, 1.0)
    entropy = -(probs * probs.log()).sum(dim=1) / float(np.log(scores.shape[1]))
    confidence = (
        scores.gather(1, pred.unsqueeze(1)).squeeze(1) if pred.shape[0] else scores.new_zeros(0)
    )
    return confidence, entropy


class _Bucket(NamedTuple):
    """What the sums of one set of metrics cover.

    Attributes:
        view: ``grouped`` for the behaviour groups, empty for the trained classes.
        slice_name: Name of the filter, empty for the whole scene.
        window: Suffix of the range window, empty for the unclipped one.
    """

    view: str
    slice_name: str
    window: str


class _StatRow(NamedTuple):
    """One statistic of a metric in one frame, a row of ``segmentation_stats``."""

    frame_id: int
    bucket: _Bucket
    metric: str
    statistic: str
    value: Float64[np.ndarray, "..."]


class Segmentation3DPointCloudMetricSuite(StoredSegmentationSuite[PointResults]):
    """Hands every frame's points to the injected metrics, per view, filter and range.

    Point-level metrics (error clusters, neighbourhood-tolerant error, partial
    detection, calibration, entropy) are injected as stateless components.
    """

    prefix = "seg3d_pt"

    def __init__(
        self,
        components: list[Metric[PointResults]],
        num_classes: int,
        ignore_index: int = -1,
        class_names: tuple[str, ...] | None = None,
        ranges: tuple[MetricRange, ...] = (
            MetricRange("0-50m", 0.0, 50.0),
            MetricRange("50-90m", 50.0, 90.0),
            MetricRange("90-121m", 90.0, 121.0),
            MetricRange("0-121m", 0.0, 121.0),
        ),
        class_table: Segmentation3DClassTable | None = None,
        grouped_components: list[Metric[PointResults]] | None = None,
        **kwargs: Any,
    ) -> None:
        """Validate the taxonomy setup and register the filters.

        Args:
            components: Injected point-level metrics, as in :class:`MetricSuite`.
            num_classes: Number of trained classes the score columns carry.
            ignore_index: Target label excluded from every metric.
            class_names: Ordered class names of length ``num_classes`` for metric keys, or
                ``None``.
            ranges: Radial windows every key is also emitted for.
            class_table: Behaviour groups of the classes of ``class_names``, defining the
                folded view. Comes together with ``grouped_components``.
            grouped_components: Metrics reading the behaviour-group view under the
                ``grouped/`` key prefix.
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
        if self.num_classes < 2:
            raise ValueError("num_classes must be >= 2 (entropy is normalized by log C).")
        # The behaviour-group view reads the same frames: the labels are folded, and the
        # uncertainty scalars are reduced from the folded softmax. grouped_components read that
        # view under grouped/.
        self._grouped_components = list(grouped_components) if grouped_components else []
        if (class_table is None) != (not self._grouped_components):
            raise ValueError(
                "class_table and grouped_components come together: the groups define "
                "the folded view, the components read it."
            )
        self._group_lut = None if class_table is None else class_table.group_index
        self._grouped_taxonomy: PointTaxonomy | None = None
        if class_table is not None:
            num_groups = len(class_table.group_names)
            if num_groups < 2:
                raise ValueError("class_table must keep >= 2 groups (entropy normalization).")
            self._grouped_taxonomy = PointTaxonomy(
                num_groups, self.ignore_index, tuple(class_table.group_names)
            )
            # Column-folding matrix marginalizing scores over grouped members.
            fold = np.zeros((self.num_classes, num_groups), dtype=np.float32)
            fold[np.arange(self.num_classes), self._group_lut] = 1.0
            self._score_fold = fold
        self._register_component_filters()
        # Sums over the frames of this rank. The ranks exchange them through the result files.
        self._totals: dict[_Bucket, PointTotals] = {}
        self._count_metrics: Mapping[_Bucket, Mapping[str, PointMetric]] = {}
        self._workers = EvaluationWorkers(0)

    def reset(self) -> None:
        """Clear the sums, and count in this process until an evaluation brings its workers."""
        super().reset()
        self._totals = {}
        self._count_metrics = {}
        self._workers = EvaluationWorkers(0)

    def use_workers(self, workers: EvaluationWorkers) -> None:
        """Count the points in the workers of an evaluation.

        Args:
            workers: The workers.
        """
        self._workers = workers

    def _filterable_components(self) -> list[Metric[PointResults]]:
        """Both views' components: the grouped ones read the same masks."""
        return [*self.components, *self._grouped_components]

    def _active_grouped_components(self) -> list[Metric[PointResults]]:
        return [
            component for component in self._grouped_components if self._stage in component.stages
        ]

    def _views(self) -> Mapping[str, tuple[PointTaxonomy, list[Metric[PointResults]]]]:
        """Classes and active metrics of every view that reports at the stage."""
        views = {"": (self.taxonomy, self.active_components())}
        if self._grouped_taxonomy is not None:
            views[_GROUPED_VIEW] = (self._grouped_taxonomy, self._active_grouped_components())
        return {view: content for view, content in views.items() if content[1]}

    def _needs_boxes(self) -> bool:
        """Whether a component reporting at this stage reads the detection GT.

        Stage-scoped like the filter keys: a test-only box reader must not make
        another stage demand annotations it never reports on.
        """
        return any(component.needs_boxes for component in self._reported_components())

    def runs_at(self, stage: EvalStage) -> bool:
        """Whether any component, per-class or grouped, reports at ``stage``.

        Args:
            stage: Evaluation stage to probe.

        Returns:
            Whether at least one component reports at ``stage``.
        """
        return super().runs_at(stage) or any(
            stage in component.stages for component in self._grouped_components
        )

    def compute(self) -> MetricReport:
        """Per-class components on the trained view, grouped ones under ``grouped/``.

        Returns:
            The suite's report, the grouped view's keys under the ``grouped`` view.
        """
        self._log_coverage()

        def totals(
            view: str, metric_range: MetricRange | None, metric_filter: MetricFilter
        ) -> PointResults:
            return self._totals_of(self._bucket(view, metric_range, metric_filter))

        return self._report(totals)

    def _report(
        self, results_of: Callable[[str, MetricRange | None, MetricFilter], PointResults]
    ) -> MetricReport:
        """Run the metrics of every view.

        Args:
            results_of: Gives the sums of a view, range window and filter.

        Returns:
            The suite's report.
        """
        report = MetricReport()
        for view, (_, components) in self._views().items():
            report.merge(self._compute_report(components, partial(results_of, view)), view=view)
        return report

    def _bucket(
        self, view: str, metric_range: MetricRange | None, metric_filter: MetricFilter
    ) -> _Bucket:
        window = "" if metric_range is None else range_suffix(metric_range)
        return _Bucket(view, self._slice_name(metric_filter), window)

    def state_for(
        self, metric_range: MetricRange | None, metric_filter: MetricFilter = IDENTITY
    ) -> PointResults:
        """The sums of this rank on the trained classes, for a range and a region.

        Args:
            metric_range: Radial window in meters, or ``None`` for no clipping.
            metric_filter: Spatial filter selecting the bucket's points.

        Returns:
            The sums of the bucket.
        """
        return self._totals_of(self._bucket("", metric_range, metric_filter))

    def _totals_of(self, bucket: _Bucket) -> PointTotals:
        """The sums of one bucket.

        Raises:
            ValueError: If the frames were counted for the metrics of another stage.
        """
        totals = self._totals or self._new_totals()
        if bucket not in totals:
            raise ValueError(
                f"No frame was counted for {bucket}. Bind the stage the suite reports before its "
                "first update, the points are not kept."
            )
        return totals[bucket]

    def _new_totals(self) -> dict[_Bucket, PointTotals]:
        """Sums without a frame for everything the stage reports."""
        return {
            self._bucket(view, metric_range, metric_filter): PointTotals(
                taxonomy, self._window_metrics(components, metric_range)
            )
            for view, (taxonomy, view_components) in self._views().items()
            for metric_filter, components in self._filter_groups(view_components)
            for metric_range, _ in self._stage_windows()
        }

    @staticmethod
    def _window_metrics(
        components: Sequence[Metric[PointResults]], metric_range: MetricRange | None
    ) -> Sequence[Metric[PointResults]]:
        """The metrics reported for a window, a range-invariant one only without clipping."""
        return [c for c in components if metric_range is None or not c.range_invariant]

    def requirements(self) -> MetricRequirements:
        """The segmentation frames with their scores, plus what the config reads.

        Returns:
            The requirements at this suite instance's stage.
        """
        return MetricRequirements(
            segmentation3d=True,
            scores=True,
            frame_meta=self._filters_need_frame_meta(),
            gt_boxes=self._needs_boxes(),
        )

    def update(self, eval_output: EvalOutput) -> None:
        """Count one batch of frames and let go of their points.

        The softmax is reduced on its own device, so only the per-point scalars cross to
        the CPU.

        Args:
            eval_output: The typed eval output the model built for one batch.
        """
        if not self._totals:
            self._totals = self._new_totals()
            self._count_metrics = self._metrics_without_filter()
        for frame in self._scored_frames(eval_output):
            points_by_view = self._points_by_view(frame)
            self._note_frame()
            points = points_by_view[""]
            # The points go in on the device the model left them on, so a filter that accepts
            # tensors masks them there; any other gets the host copy. Filters convert to float64
            # themselves.
            point_masks, box_masks, available = self._filter_masks(
                frame.frame_meta,
                frame.coord.detach().to(dtype=torch.float32),
                torch.from_numpy(points.coord),
                points.gt_boxes,
                self._stage_filter_keys(),
            )
            for metric_filter, _ in self._filter_groups(self._reported_components()):
                index = self._filter_index(metric_filter)
                if index is not None and available[index]:
                    self._cover_frame(metric_filter, frame.frame_id)
            buckets, selections = [], []
            for view, (taxonomy, components) in self._views().items():
                for metric_filter, _ in self._filter_groups(components):
                    index = self._filter_index(metric_filter)
                    if index is not None and not available[index]:
                        # A scene without a lanelet map, left out of the slice
                        continue
                    kept_points = None if index is None else point_masks[:, index].numpy()
                    kept_boxes = None if index is None else box_masks[:, index].numpy()
                    for metric_range, _ in self._stage_windows():
                        bucket = self._bucket(view, metric_range, metric_filter)
                        buckets.append(bucket)
                        selections.append(
                            PointSelection(
                                view=view,
                                taxonomy=taxonomy,
                                metrics=self._count_metrics[bucket],
                                metric_range=metric_range,
                                points=kept_points,
                                boxes=kept_boxes,
                            )
                        )
            self._workers.submit(
                PointCountTask(points_by_view, selections),
                partial(self._add_counts, buckets, frame.frame_id),
            )

    def _add_counts(
        self,
        buckets: Sequence[_Bucket],
        frame_id: int | None,
        counts: Sequence[Mapping[str, PointStats]],
    ) -> None:
        """Add what the metrics counted in one frame.

        Args:
            buckets: The buckets the frame belongs to.
            frame_id: Index of the frame in its split, or ``None``.
            counts: The counts of every bucket, by the name of the metric.
        """
        for bucket, stats in zip(buckets, counts, strict=True):
            self._totals[bucket].add(stats, frame_id)

    def _metrics_without_filter(self) -> dict[_Bucket, Mapping[str, PointMetric]]:
        """The metrics of every bucket for the workers, which get the points already filtered.

        A region filter holds the lanelet maps it loaded, far too much to send with every frame.
        """
        copies: dict[int, PointMetric] = {}
        for totals in self._totals.values():
            for metric in totals.metrics.values():
                if id(metric) not in copies:
                    copies[id(metric)] = copy(metric)
                    copies[id(metric)].filter = IDENTITY
        return {
            bucket: {name: copies[id(metric)] for name, metric in totals.metrics.items()}
            for bucket, totals in self._totals.items()
        }

    def _points_by_view(self, frame: Segmentation3DEvalFrame) -> Mapping[str, FramePoints]:
        """The points of one frame on the host, checked once for every bucket.

        Args:
            frame: The frame.

        Returns:
            The points labelled with the trained classes, and with the behaviour groups when a
            metric reads them.

        Raises:
            ValueError: If the frame carries no probabilities, a predicted label outside the
                classes, or no boxes although a metric reads them.
        """
        if frame.scores is None:
            raise ValueError(
                "The point cloud suite reads the per-class scores of every point, the "
                "segmentation predictions of the model must carry them."
            )
        coord = frame.coord.detach().to(dtype=torch.float32)
        pred = frame.pred.detach().reshape(-1).to(dtype=torch.long)
        target = frame.target.detach().reshape(-1).to(dtype=torch.long)
        scores = frame.scores.detach().to(dtype=torch.float32)
        num_points = coord.shape[0]
        if num_points and scores.shape[1] != self.num_classes:
            raise ValueError(
                f"scores carry {scores.shape[1]} columns for {self.num_classes} "
                "classes, the entropy normalization would silently drift."
            )
        if num_points:
            row_sums = scores.sum(dim=1)
            if float(scores.min()) < 0.0 or not torch.allclose(
                row_sums, torch.ones_like(row_sums), atol=1e-3
            ):
                raise ValueError(
                    "scores must be softmax probabilities, the confidence and the "
                    "grouped fold read them as such."
                )
        if num_points:
            pred_min, pred_max = (int(v) for v in torch.aminmax(pred))
            if pred_min < 0 or pred_max >= scores.shape[1]:
                raise ValueError("predicted labels must index the score columns.")
        boxes = frame.gt_boxes
        labels = frame.gt_box_labels
        if self._needs_boxes() and (boxes is None or labels is None):
            raise ValueError(
                "a configured component reads detection ground truth, the segmentation "
                "frames must carry gt_boxes and gt_box_labels (empty tensors for a frame "
                "without objects)."
            )
        confidence_values, entropy = _reduce_scores(scores, pred)
        # Both views share the coordinates and the boxes
        coordinates = coord.cpu().numpy()
        gt_boxes = (
            np.zeros((0, MIN_BOX_PARAMS), dtype=np.float32)
            if boxes is None
            else boxes.detach().to(dtype=torch.float32).cpu().numpy()
        )
        gt_box_labels = (
            np.zeros(0, dtype=np.int64)
            if labels is None
            else labels.detach().to(dtype=torch.long).cpu().numpy()
        )
        pred_labels, target_labels = pred.cpu().numpy(), target.cpu().numpy()
        points = {
            "": FramePoints(
                coord=coordinates,
                pred=pred_labels,
                target=target_labels,
                confidence=confidence_values.cpu().numpy(),
                entropy=entropy.cpu().numpy(),
                gt_boxes=gt_boxes,
                gt_box_labels=gt_box_labels,
            )
        }
        if self._group_lut is not None and self._active_grouped_components():
            folded_scores = scores @ torch.as_tensor(self._score_fold, device=scores.device)
            folded_pred = fold_labels_tensor(pred, self._group_lut)
            confidence_values, entropy = _reduce_scores(folded_scores, folded_pred)
            points[_GROUPED_VIEW] = FramePoints(
                coord=coordinates,
                pred=fold_labels(pred_labels, self._group_lut),
                target=fold_labels(target_labels, self._group_lut),
                confidence=confidence_values.cpu().numpy(),
                entropy=entropy.cpu().numpy(),
                gt_boxes=gt_boxes,
                gt_box_labels=gt_box_labels,
            )
        return points

    def _filter_masks(
        self,
        frame_meta: FrameMetaSample | None,
        coord: Float[torch.Tensor, "num_points dims"],
        coord_cpu: Float[torch.Tensor, "num_points dims"],
        boxes_np: np.ndarray,
        active: Any,
    ) -> tuple[
        Bool[torch.Tensor, "num_points num_filters"],
        Bool[torch.Tensor, "num_boxes num_filters"],
        list[bool],
    ]:
        """Resolve every configured filter to one keep-mask column, for points and boxes.

        A filter the stage does not read, and a scene the filter has no map for, keep
        nothing and are flagged unavailable, so the frame drops out of that slice
        instead of leaking into it.

        Args:
            frame_meta: Metadata of the frame, read by the filters.
            coord: ``(N, 3+)`` point coordinates of the frame, on any device.
            coord_cpu: The same coordinates on the CPU, read by the filters that do not
                accept tensors.
            boxes_np: ``(M, 7+)`` detection GT boxes of the frame.
            active: Cache keys of the filters this stage reads.

        Returns:
            The ``(N, F)`` point mask, the ``(M, F)`` box mask, one column per filter,
            both on the CPU, and per filter whether it covered this frame.
        """
        num_points = coord.shape[0]
        xyz = coord[:, :3]
        host_xyz = coord_cpu[:, :3].numpy()
        columns = []
        box_columns = []
        available = []
        for index, metric_filter in enumerate(self._component_filters):
            is_available = metric_filter.cache_key in active and self._frame_available(
                index, metric_filter, frame_meta
            )
            available.append(is_available)
            if not is_available:
                columns.append(torch.zeros(num_points, dtype=torch.bool, device=coord.device))
                box_columns.append(torch.zeros(boxes_np.shape[0], dtype=torch.bool))
                continue
            # Points go in as xyz only, boxes as full rows for footprint-overlap membership.
            columns.append(self._keep_points(metric_filter, xyz, frame_meta, lambda: host_xyz))
            box_columns.append(
                torch.as_tensor(metric_filter.keep_boxes(boxes_np, frame_meta), dtype=torch.bool)
            )
        return (
            self._stack_masks(columns, num_points),
            self._stack_masks(box_columns, boxes_np.shape[0]),
            available,
        )

    def _stack_masks(
        self, columns: list[Bool[torch.Tensor, " num_rows"]], num_rows: int
    ) -> Bool[torch.Tensor, "num_rows num_filters"]:
        """Stack one keep-mask column per filter into a ``(num_rows, F)`` tensor on the CPU.

        The columns of a frame's points come stacked off their device in one copy.

        Args:
            columns: One boolean column per configured filter, all on one device.
            num_rows: Rows the masks cover, points or boxes of the frame.

        Returns:
            The stacked mask, on the CPU.
        """
        if not num_rows or not columns:
            return torch.zeros((num_rows, len(columns)), dtype=torch.bool)
        return torch.stack(columns, dim=1).cpu()

    def result_tables(self, writes_boxes: bool) -> Sequence[ResultTable]:
        """Tables the suite writes, the recorder adds the points themselves.

        Args:
            writes_boxes: Unused, the sums are the only table of the suite.

        Returns:
            The table of the sums.
        """
        return [SegmentationStatsTable()]

    def compute_local(
        self, writer: ResultWriter, frames: FrameLog, workers: EvaluationWorkers
    ) -> None:
        """Write the sums over the frames of this rank.

        Args:
            writer: Writer of the result files of this rank.
            frames: Frames this rank evaluated.
            workers: Unused, :meth:`update` handed them the points.
        """
        self._write_coverage(frames)
        rows = [
            _StatRow(frame_id, bucket, metric, statistic, value)
            for bucket, totals in self._totals.items()
            for frame_id, stats_by_metric in totals.parts()
            for metric, stats in stats_by_metric.items()
            for statistic, value in stats.to_arrays().items()
        ]
        if not rows:
            return
        name = pa.string()
        writer.write(
            SegmentationStatsTable,
            {
                "frame_id": pa.array([row.frame_id for row in rows], pa.int64()),
                "suite": pa.repeat(pa.scalar(self.prefix, name), len(rows)),
                "view": pa.array([row.bucket.view for row in rows], name),
                "slice": pa.array([row.bucket.slice_name for row in rows], name),
                "window": pa.array([row.bucket.window for row in rows], name),
                "metric": pa.array([row.metric for row in rows], name),
                "statistic": pa.array([row.statistic for row in rows], name),
                "shape": pa.array([row.value.shape for row in rows], pa.list_(pa.int32())),
                "values": pa.array([row.value.ravel() for row in rows], pa.list_(pa.float64())),
            },
        )

    def finalize(self, reader: ResultReader) -> MetricReport:
        """Compute the metrics from the sums of every rank.

        Args:
            reader: Reader of the result files.

        Returns:
            The suite's report.
        """
        self._log_stored_coverage(reader)
        stored = StoredPointStats(reader, self.prefix)
        views = self._views()

        def results(
            view: str, metric_range: MetricRange | None, metric_filter: MetricFilter
        ) -> PointResults:
            taxonomy, components = views[view]
            metrics = next(
                group
                for known, group in self._filter_groups(components)
                if known.cache_key == metric_filter.cache_key
            )
            bucket = self._bucket(view, metric_range, metric_filter)
            return StoredPointResults(
                stored.metrics_of(bucket.view, bucket.slice_name, bucket.window),
                taxonomy,
                self._window_metrics(metrics, metric_range),
                self._num_stored_frames(reader, metric_filter),
            )

        return self._report(results)


def normalized_entropy(
    scores: Float[np.ndarray, "num_points num_classes"],
) -> Float[np.ndarray, " num_points"]:
    """Per-point Shannon entropy of the softmax distribution, normalized to [0, 1].

    Args:
        scores: Softmax scores ``(N, C)``.

    Returns:
        Per-point normalized entropy ``(N,)``.
    """
    num_classes = scores.shape[1]
    probs = np.clip(scores, 1e-12, 1.0)
    entropy = -np.sum(probs * np.log(probs), axis=1)
    return entropy / np.log(num_classes)


def confidence(
    scores: Float[np.ndarray, "num_points num_classes"],
) -> Float[np.ndarray, " num_points"]:
    """Per-point max softmax probability.

    Matches :attr:`~autoware_ml.metrics.segmentation3d.points.FramePoints.confidence` for an argmax
    prediction, which is what a reference implementation of the reduction at update needs.

    Args:
        scores: Softmax scores ``(N, C)``.

    Returns:
        Per-point maximum probability ``(N,)``.
    """
    return scores.max(axis=1)
