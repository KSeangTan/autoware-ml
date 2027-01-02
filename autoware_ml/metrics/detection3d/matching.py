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

"""Matching math and the memoizing detection state shared by the metrics.

Metrics ask a :class:`Detection3DState` for match curves and turn them into AP,
APH, NDS, or TP errors. The state memoizes per class and threshold, so the
expensive matching runs once and is shared across every metric. Matching is
greedy and score-ordered with a configurable cost: nuScenes-style BEV center
distance by default, corner distance optionally.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import pi
from typing import NamedTuple, Self

import numpy as np
import torch
from jaxtyping import Bool, Float, Float64, Int, Int64

from autoware_ml.metrics.base import MetricRange
from autoware_ml.metrics.detection3d.geometry import (
    corner_displacement_matrix,
    corner_displacements,
    nearest_surface_distances,
)
from autoware_ml.metrics.detection3d.structures import (
    ApMetrics,
    BoxTtc,
    ClassAgnosticMatches,
    CurveMetrics,
    Detection3DSample,
    MatchCurve,
    MatchErrors,
    ScoredMatches,
    SelectedTpErrors,
    TpErrorSet,
)
from autoware_ml.types.metrics import MatchCost

# Cost of pairing every prediction with every ground truth box of one frame and class.
CostFunction = Callable[
    [
        Float64[np.ndarray, "num_predictions num_pred_box_params"],
        Float64[np.ndarray, "num_gt_boxes num_gt_box_params"],
    ],
    Float64[np.ndarray, "num_predictions num_gt_boxes"],
]


MISSING_TTC = (
    "A metric needs per-box TTC (time-to-collision), build the suite with a collision provider."
)


def cost_center(
    pred_boxes: Float64[np.ndarray, "num_predictions num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_gt_boxes num_gt_box_params"],
) -> Float64[np.ndarray, "num_predictions num_gt_boxes"]:
    """BEV center distance for every prediction and ground-truth pair, ``(P, G)``.

    Args:
        pred_boxes: Prediction box rows ``(P, 7+)``.
        gt_boxes: Ground-truth box rows ``(G, 7+)``.

    Returns:
        The ``(P, G)`` cost matrix in meters.
    """
    return np.linalg.norm(pred_boxes[:, None, :2] - gt_boxes[None, :, :2], axis=2)


def cost_corner(
    pred_boxes: Float64[np.ndarray, "num_predictions num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_gt_boxes num_gt_box_params"],
) -> Float64[np.ndarray, "num_predictions num_gt_boxes"]:
    """Mean BEV corner distance for every prediction and ground-truth pair, ``(P, G)``.

    Args:
        pred_boxes: Prediction box rows ``(P, 7+)``.
        gt_boxes: Ground-truth box rows ``(G, 7+)``.

    Returns:
        The ``(P, G)`` cost matrix in meters.
    """
    return corner_displacement_matrix(pred_boxes, gt_boxes)


def cost_function(match_cost: MatchCost) -> CostFunction:
    """Return the matching cost function of a cost.

    Args:
        match_cost: The configured matching cost.

    Returns:
        The cost function computing a ``(P, G)`` matrix.
    """
    if match_cost is MatchCost.CENTER:
        return cost_center
    if match_cost is MatchCost.CORNER:
        return cost_corner
    raise ValueError(f"Unknown match cost {match_cost!r}.")


def _distance_mask(
    boxes: Float[torch.Tensor, "num_boxes num_box_params"],
    min_distance: float,
    max_distance: float | None,
) -> Bool[torch.Tensor, " num_boxes"]:
    """Boolean mask selecting boxes within a radial distance window (XY norm)."""
    if boxes.numel() == 0:
        return torch.zeros((boxes.shape[0],), dtype=torch.bool, device=boxes.device)

    distances = torch.linalg.vector_norm(boxes[:, :2].to(dtype=torch.float32), dim=1)
    mask = distances >= min_distance
    if max_distance is not None:
        mask &= distances < max_distance
    return mask


def labels_outside_classes(labels: Int[torch.Tensor, " num_boxes"], num_classes: int) -> bool:
    """Whether a label lies outside the class indices of a suite.

    Args:
        labels: Class index of every box.
        num_classes: Number of classes of the suite.

    Returns:
        True if a label is negative or not below ``num_classes``.
    """
    return bool(((labels < 0) | (labels >= num_classes)).any())


def gt_keep_mask(
    gt_boxes: Float[torch.Tensor, "num_gt_boxes num_gt_box_params"],
    gt_labels: Int64[torch.Tensor, " num_gt_boxes"],
    gt_num_points: Int[torch.Tensor, " num_gt_boxes"] | None,
    max_distances: Float64[torch.Tensor, " num_classes"] | None,
    min_num_points: int,
) -> Bool[torch.Tensor, " num_gt_boxes"]:
    """Build the per-frame GT keep mask applied at accumulation time.

    Combines per-class distance caps and the minimum LiDAR point count into one
    boolean mask, so the suite stores only kept GT.

    Args:
        gt_boxes: Ground-truth box tensor ``(G, 7+)``.
        gt_labels: Integer class labels ``(G,)``, every one a class of ``max_distances``.
        gt_num_points: Lidar points per box, or ``None`` to skip the point-count filter.
        max_distances: Maximum evaluation distance of every class in meters, by label, or
            ``None`` to skip the distance filter.
        min_num_points: Minimum lidar points for a box to count.

    Returns:
        Boolean keep mask ``(G,)``.

    Raises:
        ValueError: If a label is negative while ``max_distances`` is set.
    """
    keep = torch.ones(gt_boxes.shape[0], dtype=torch.bool, device=gt_boxes.device)

    if max_distances is not None:
        # A negative label would index the caps from the end and take the cap of another
        # class without an error. A label beyond the last class raises on its own.
        if bool((gt_labels < 0).any()):
            raise ValueError(
                f"gt_labels must not be negative to read the max distances, got "
                f"{gt_labels[gt_labels < 0].unique().tolist()}."
            )
        distances = torch.linalg.vector_norm(gt_boxes[:, :2].to(dtype=torch.float32), dim=1)
        # Compared in float64, so a cap that float32 rounds up (50.2 to 50.2000008) does not
        # keep a box just beyond it. A box drops only when it is beyond its cap, so a NaN
        # distance stays in the ground truth instead of vanishing from the counts.
        caps = max_distances.to(gt_boxes.device)[gt_labels]
        keep &= ~(distances.to(dtype=torch.float64) > caps)

    if min_num_points > 0 and gt_num_points is not None:
        keep &= gt_num_points >= min_num_points

    return keep


def _slice_sample(
    sample: Detection3DSample,
    gt_keep: Bool[torch.Tensor, " num_gt_boxes"],
    ignored_keep: Bool[torch.Tensor, " num_ignored_boxes"],
    pred_keep: Bool[torch.Tensor, " num_predictions"],
) -> Detection3DSample:
    """Return a new sample with GT, ignored GT and predictions sliced by boolean masks.

    The sample is built without validation: masking a valid sample by masks of its own sides
    keeps every dtype, rank and row count, and this runs per frame of every range bucket.
    """
    return Detection3DSample.model_construct(
        pred_boxes=sample.pred_boxes[pred_keep],
        pred_scores=sample.pred_scores[pred_keep],
        pred_labels=sample.pred_labels[pred_keep],
        gt_boxes=sample.gt_boxes[gt_keep],
        gt_labels=sample.gt_labels[gt_keep],
        ignored_gt_boxes=sample.ignored_gt_boxes[ignored_keep],
        ignored_gt_labels=sample.ignored_gt_labels[ignored_keep],
        gt_ttc=None if sample.gt_ttc is None else sample.gt_ttc[gt_keep],
        pred_ttc=None if sample.pred_ttc is None else sample.pred_ttc[pred_keep],
        ttc_covered=sample.ttc_covered,
        pred_ids=None if sample.pred_ids is None else sample.pred_ids[pred_keep],
        gt_ids=None if sample.gt_ids is None else sample.gt_ids[gt_keep],
        frame_id=sample.frame_id,
    )


def clip_to_range(
    samples: list[Detection3DSample],
    metric_range: MetricRange,
) -> list[Detection3DSample]:
    """Clip the GT, the ignored GT and the predictions to a radial distance window.

    Args:
        samples: Accumulated per-frame samples.
        metric_range: Radial window in meters.

    Returns:
        New samples with boxes outside the window removed.
    """
    return [
        _slice_sample(
            sample,
            gt_keep=_distance_mask(
                sample.gt_boxes, metric_range.min_distance, metric_range.max_distance
            ),
            ignored_keep=_distance_mask(
                sample.ignored_gt_boxes, metric_range.min_distance, metric_range.max_distance
            ),
            pred_keep=_distance_mask(
                sample.pred_boxes, metric_range.min_distance, metric_range.max_distance
            ),
        )
        for sample in samples
    ]


def labels_to_evaluate(
    samples: list[Detection3DSample],
    class_names: tuple[str, ...] | None,
) -> list[int]:
    """All class indices when ``class_names`` is given, else only present labels.

    Args:
        samples: Accumulated per-frame samples.
        class_names: Class names in label order, or ``None``.

    Returns:
        The class indices to evaluate.
    """
    if class_names is not None:
        return list(range(len(class_names)))
    if not samples:
        return []
    labels = torch.unique(torch.cat([sample.gt_labels.reshape(-1) for sample in samples]))
    return [int(label) for label in labels.tolist() if int(label) >= 0]


class GreedyMatch(NamedTuple):
    """Result of one claim pass, aligned to the predictions in the order the matcher got them.

    Attributes:
        is_tp: Whether the prediction claimed a ground truth box the metrics count.
        matched_gt_index: Index of the claimed counted box, -1 for a prediction without one. Over
            several frames the index runs through the counted boxes of the frames in order.
        ignored: Whether the prediction claimed an ignored ground truth box instead, which
            leaves it out of the evaluation as neither a true nor a false positive.
    """

    is_tp: Bool[np.ndarray, " num_predictions"]
    matched_gt_index: Int64[np.ndarray, " num_predictions"]
    ignored: Bool[np.ndarray, " num_predictions"]


class _ClaimPool:
    """Ground truth boxes of one kind that the predictions claim, one prediction per box.

    A prediction claims only a box of its own frame. The pool keeps for every prediction its
    costs to the boxes of its frame, these boxes in ascending cost order and the flat index of
    the first of them, so a claim walks one short row and returns a flat box index.
    """

    __slots__ = ("_cost_rows", "_candidate_rows", "_offsets", "_box_is_claimed")

    def __init__(
        self, frame_costs: Sequence[Float[np.ndarray, "frame_predictions frame_boxes"]]
    ) -> None:
        """Order the boxes of every frame by cost, once for every threshold.

        Args:
            frame_costs: Per frame, the match cost of every prediction and box pair.
        """
        self._cost_rows: list[Float[np.ndarray, " frame_boxes"]] = []
        self._candidate_rows: list[list[int]] = []
        self._offsets: list[int] = []
        num_boxes = 0
        for costs in frame_costs:
            self._cost_rows.extend(costs)
            # The stable sort keeps the lowest index first among equal costs, the argmin tie rule
            self._candidate_rows.extend(np.argsort(costs, axis=1, kind="stable").tolist())
            self._offsets.extend([num_boxes] * costs.shape[0])
            num_boxes += costs.shape[1]
        self._box_is_claimed = np.zeros(num_boxes, dtype=bool)

    def release(self) -> None:
        """Free every box for the next claim pass."""
        self._box_is_claimed[:] = False

    def claim(self, pred_index: int, threshold: float) -> int:
        """Claim the nearest unclaimed box of the frame of a prediction within the threshold.

        Args:
            pred_index: Index of the prediction.
            threshold: Largest match cost.

        Returns:
            Flat index of the claimed box, -1 when no unclaimed box lies within the threshold.
        """
        costs = self._cost_rows[pred_index]
        offset = self._offsets[pred_index]
        # Past the threshold nothing later in the ascending order can match either
        for candidate in self._candidate_rows[pred_index]:
            if costs[candidate] > threshold:
                return -1
            flat = offset + candidate
            if not self._box_is_claimed[flat]:
                self._box_is_claimed[flat] = True
                return flat
        return -1


class GreedyMatcher:
    """Score-ordered greedy matching of predictions to counted and ignored ground truth boxes.

    In score order every prediction claims its nearest unclaimed counted box of its frame
    within the threshold. A prediction left without one claims its nearest unclaimed ignored
    box within the threshold instead, one prediction per box, so a duplicate stays a false
    positive. The costs, the candidate order and the score order are threshold independent, so
    they are built once here and :meth:`match` runs only the claim pass of its threshold.

    Attributes:
        score_order: Indices of the predictions by descending score, the order they claim in.
    """

    __slots__ = ("score_order", "_counted", "_ignored")

    def __init__(
        self,
        frame_costs: Sequence[Float[np.ndarray, "frame_predictions frame_gt_boxes"]],
        frame_ignored_costs: Sequence[Float[np.ndarray, "frame_predictions frame_ignored_boxes"]],
        pred_scores: Float[np.ndarray, " num_predictions"],
    ) -> None:
        """Prepare the claim order of the predictions and of the boxes they can claim.

        Args:
            frame_costs: Per frame, the match cost of every prediction and counted box pair.
            frame_ignored_costs: Per frame, the match cost of every prediction and ignored box
                pair.
            pred_scores: Confidences of the predictions of all frames, in frame order.
        """
        self.score_order: Int64[np.ndarray, " num_predictions"] = np.argsort(
            -pred_scores, kind="stable"
        )
        self._counted = _ClaimPool(frame_costs)
        self._ignored = _ClaimPool(frame_ignored_costs)

    @classmethod
    def from_centers(
        cls,
        gt_centers: Float[np.ndarray, "num_gt_boxes center_params"],
        ignored_centers: Float[np.ndarray, "num_ignored_boxes center_params"],
        pred_centers: Float[np.ndarray, "num_predictions center_params"],
        pred_scores: Float[np.ndarray, " num_predictions"],
    ) -> GreedyMatcher:
        """Build the matcher of one frame by BEV center distance.

        Args:
            gt_centers: Counted ground truth BEV centers ``(G, 2+)``.
            ignored_centers: Ignored ground truth BEV centers ``(I, 2+)``.
            pred_centers: Prediction BEV centers ``(P, 2+)``.
            pred_scores: Prediction confidences ``(P,)``.

        Returns:
            The matcher, its thresholds are center distances in meters.
        """
        return cls(
            [cost_center(pred_centers, gt_centers)],
            [cost_center(pred_centers, ignored_centers)],
            pred_scores,
        )

    def match(self, threshold: float) -> GreedyMatch:
        """Run the claim pass at one threshold.

        Args:
            threshold: Largest match cost of a claim.

        Returns:
            The match of every prediction.
        """
        num_predictions = self.score_order.shape[0]
        is_tp = np.zeros(num_predictions, dtype=bool)
        matched_gt_index = np.full(num_predictions, -1, dtype=np.int64)
        ignored = np.zeros(num_predictions, dtype=bool)
        self._counted.release()
        self._ignored.release()
        for pred_index in self.score_order.tolist():
            box = self._counted.claim(pred_index, threshold)
            if box >= 0:
                is_tp[pred_index] = True
                matched_gt_index[pred_index] = box
                continue
            ignored[pred_index] = self._ignored.claim(pred_index, threshold) >= 0
        return GreedyMatch(is_tp, matched_gt_index, ignored)


class PreparedLabel:
    """One class's boxes across all frames, flattened in global score order.

    Everything threshold-independent is done once here (masking, tensor to
    NumPy conversion, the per-frame cost matrices, and the global score sort),
    so :class:`Detection3DState` builds this once per label and matches every
    threshold against it. Per-frame boxes are concatenated in frame order and
    stably sorted by descending score. Greedy claims never cross frames, so
    the flat order matches per-frame greedy matching exactly. The ignored ground truth
    boxes of every frame are costed alongside, see :class:`GreedyMatcher`.
    """

    __slots__ = ("total_gt", "pred_boxes", "scores", "gt_flat", "pred_ttc", "gt_ttc", "_matcher")

    def __init__(self, samples: list[Detection3DSample], label: int, cost_fn: CostFunction) -> None:
        """Mask, convert and cost the label's boxes across all frames, in score order.

        Args:
            samples: Per-frame detection samples.
            label: Class index this preparation is for.
            cost_fn: ``cost_fn(pred_boxes, gt_boxes)`` returning the ``(P, G)`` cost matrix.
        """
        pred_chunks: list[np.ndarray] = []
        score_chunks: list[np.ndarray] = []
        cost_frames: list[Float64[np.ndarray, "frame_predictions frame_gt_boxes"]] = []
        ignored_cost_frames: list[Float64[np.ndarray, "frame_predictions frame_ignored_boxes"]] = []
        gt_frames: list[np.ndarray] = []
        pred_ttc_frames = [np.zeros(0)]
        gt_ttc_frames = [np.zeros(0)]
        self.total_gt = 0
        for sample in samples:
            gt_boxes = sample.gt_boxes[sample.gt_labels == label].numpy().astype(np.float64)
            ignored_boxes = (
                sample.ignored_gt_boxes[sample.ignored_gt_labels == label]
                .numpy()
                .astype(np.float64)
            )
            self.total_gt += int(gt_boxes.shape[0])
            pred_mask = sample.pred_labels == label
            if not bool(pred_mask.any()):
                continue
            pred_boxes = sample.pred_boxes[pred_mask].numpy().astype(np.float64)
            pred_chunks.append(pred_boxes)
            score_chunks.append(sample.pred_scores[pred_mask].numpy().astype(np.float64))
            cost_frames.append(cost_fn(pred_boxes, gt_boxes))  # (P, G)
            ignored_cost_frames.append(cost_fn(pred_boxes, ignored_boxes))  # (P, I)
            gt_frames.append(gt_boxes)
            if sample.pred_ttc is not None:
                ttc = sample_ttc(sample)
                pred_ttc_frames.append(ttc.pred[pred_mask.numpy()])
                gt_ttc_frames.append(ttc.gt[(sample.gt_labels == label).numpy()])

        # In the order the matcher got the boxes, empty without a collision provider
        self.pred_ttc = np.concatenate(pred_ttc_frames)
        self.gt_ttc = np.concatenate(gt_ttc_frames)
        if not pred_chunks:
            self.pred_boxes = np.zeros((0, 7), dtype=np.float64)
            self.scores = np.zeros(0, dtype=np.float64)
            self.gt_flat = np.zeros((0, 7), dtype=np.float64)
            self._matcher = GreedyMatcher([], [], self.scores)
            return

        scores = np.concatenate(score_chunks)
        self._matcher = GreedyMatcher(cost_frames, ignored_cost_frames, scores)
        order = self._matcher.score_order
        self.pred_boxes = np.concatenate(pred_chunks)[order]
        self.scores = scores[order]
        # The matcher counts a claimed box through the frames in order, straight into gt_flat
        self.gt_flat = np.concatenate(gt_frames)

    def match(self, threshold: float) -> MatchCurve:
        """Greedy matching at one threshold over the prepared, score-ordered boxes.

        The claim pass of :class:`GreedyMatcher` does the inherently sequential part against
        precomputed cost rows, a prediction that claims an ignored box leaves the curve. Every
        error channel is then computed vectorized over all matched pairs at once.

        Args:
            threshold: Maximum match cost in meters.

        Returns:
            The score-ordered match curve at ``threshold``, without the predictions on ignored
            boxes.
        """
        num_pred = self.scores.shape[0]
        match = self._matcher.match(threshold)
        order = self._matcher.score_order
        true_positive = match.is_tp[order]
        ignored = match.ignored[order]
        matched_flat_gt = match.matched_gt_index[order]

        matched = matched_flat_gt >= 0
        pair_errors = match_errors(self.pred_boxes[matched], self.gt_flat[matched_flat_gt[matched]])
        errors = np.full((len(pair_errors), num_pred), np.nan, dtype=np.float64)
        errors[:, matched] = pair_errors
        counted = ~ignored
        return match_curve(
            self.total_gt,
            self.scores[counted],
            true_positive[counted],
            MatchErrors._make(errors[:, counted]),
        )

    def match_ttc(self, threshold: float) -> Float64[np.ndarray, " num_predictions"]:
        """Time-to-collision of every prediction of :meth:`match`, see
        :meth:`DetectionResults.match_ttc`.

        Args:
            threshold: Maximum match cost in meters.

        Returns:
            The time-to-collision in seconds.
        """
        match = self._matcher.match(threshold)
        ttc = self.pred_ttc.copy()
        ttc[match.is_tp] = self.gt_ttc[match.matched_gt_index[match.is_tp]]
        order = self._matcher.score_order
        return ttc[order][~match.ignored[order]]


def match_errors(
    pred_boxes: Float64[np.ndarray, "num_pairs num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_pairs num_gt_box_params"],
) -> MatchErrors:
    """Errors of matched pairs of boxes.

    Args:
        pred_boxes: The prediction of every pair.
        gt_boxes: The ground truth box of every pair.

    Returns:
        The errors.
    """
    return MatchErrors(
        translation_error=np.linalg.norm(pred_boxes[:, :2] - gt_boxes[:, :2], axis=1),
        orientation_error=_orientation_errors(pred_boxes, gt_boxes),
        scale_error=_scale_errors(pred_boxes, gt_boxes),
        velocity_error=_velocity_errors(pred_boxes, gt_boxes),
        corner_error=corner_displacements(pred_boxes, gt_boxes),
        nearest_surface_error=(
            nearest_surface_distances(pred_boxes) - nearest_surface_distances(gt_boxes)
        ),
    )


def match_curve(
    total_gt: int,
    scores: Float64[np.ndarray, " num_predictions"],
    true_positive: Bool[np.ndarray, " num_predictions"],
    errors: MatchErrors,
) -> MatchCurve:
    """Build the curve of one class at one threshold.

    Args:
        total_gt: Number of ground truth boxes of the class.
        scores: Confidence of every prediction, descending.
        true_positive: Whether the prediction matched a ground truth box.
        errors: Errors of every prediction, NaN without a match.

    Returns:
        The curve.
    """
    return MatchCurve(
        total_gt=total_gt,
        scores=scores,
        true_positive=true_positive,
        false_positive=~true_positive,
        heading_score=np.where(true_positive, _heading_scores(errors.orientation_error), 0.0),
        # TODO: attribute errors are not evaluated, every match carries the neutral 1.0.
        attribute_error=np.where(true_positive, 1.0, np.nan),
        translation_error=errors.translation_error,
        orientation_error=errors.orientation_error,
        scale_error=errors.scale_error,
        velocity_error=errors.velocity_error,
        corner_error=errors.corner_error,
        nearest_surface_error=errors.nearest_surface_error,
    )


def sample_ttc(sample: Detection3DSample) -> BoxTtc:
    """Time-to-collision of the boxes of a frame, infinite in a frame without a map.

    Args:
        sample: The frame.

    Returns:
        The time-to-collision of its boxes.

    Raises:
        ValueError: If the suite has no collision provider.
    """
    if sample.pred_ttc is None or sample.gt_ttc is None:
        raise ValueError(MISSING_TTC)
    pred, gt = (ttc.numpy().astype(np.float64) for ttc in (sample.pred_ttc, sample.gt_ttc))
    if not sample.ttc_covered:
        pred, gt = np.full_like(pred, np.inf), np.full_like(gt, np.inf)
    return BoxTtc(pred, gt)


def match_by_cost(
    samples: list[Detection3DSample],
    label: int,
    threshold: float,
    cost_fn: CostFunction,
) -> MatchCurve:
    """Greedy score-ordered matching for one class and threshold under ``cost_fn``.

    ``cost_fn(pred_boxes, gt_boxes)`` returns the ``(P, G)`` match-cost matrix. A
    prediction matches its lowest-cost unclaimed GT in its frame when that cost is
    within ``threshold``. Center distance reproduces the nuScenes behaviour,
    corner distance couples size and yaw into the match itself. One-threshold
    form of :class:`PreparedLabel`, which callers matching several thresholds
    should build once and reuse.

    Args:
        samples: Accumulated per-frame samples.
        label: Class label to match.
        threshold: Maximum match cost in meters.
        cost_fn: Cost function computing the ``(P, G)`` matrix.

    Returns:
        The score-ordered match curve.
    """
    return PreparedLabel(samples, label, cost_fn).match(threshold)


def ap_metrics(matches: ScoredMatches) -> ApMetrics:
    """AP, max-F1 and the optimal-confidence operating point of one class at one threshold.

    Args:
        matches: Score-ordered matches.

    Returns:
        The summary.
    """
    precision, recall = _precision_recall(
        matches.cumulative_tp, matches.cumulative_fp, matches.total_gt
    )
    f1_scores = _f1_scores(precision, recall)
    optimal_index = _max_f1_index(f1_scores)

    if optimal_index >= 0:
        max_f1 = float(f1_scores[optimal_index])
        optimal_conf = float(matches.scores[optimal_index])
        optimal_recall = float(recall[optimal_index])
        optimal_precision = float(precision[optimal_index])
    else:
        max_f1 = optimal_conf = optimal_recall = optimal_precision = np.nan

    return ApMetrics(
        ap=_interpolated_ap(precision, recall, matches.total_gt),
        max_f1=max_f1,
        optimal_conf=optimal_conf,
        optimal_index=optimal_index,
        optimal_recall=optimal_recall,
        optimal_precision=optimal_precision,
    )


def curve_metrics(curve: MatchCurve) -> CurveMetrics:
    """AP, APH, max-F1 and the optimal-confidence operating point for a curve.

    Callers holding a :class:`Detection3DState` should use its memoized
    ``curve_metrics(label, threshold)`` instead of calling this repeatedly.

    Args:
        curve: Score-ordered match curve.

    Returns:
        The curve summary.
    """
    heading_precision, heading_recall = _precision_recall(
        curve.cumulative_heading_tp, curve.cumulative_fp, curve.total_gt
    )
    summary = ap_metrics(curve)
    return CurveMetrics(
        ap=summary.ap,
        max_f1=summary.max_f1,
        optimal_conf=summary.optimal_conf,
        optimal_index=summary.optimal_index,
        optimal_recall=summary.optimal_recall,
        optimal_precision=summary.optimal_precision,
        aph=_interpolated_ap(heading_precision, heading_recall, curve.total_gt),
    )


def _precision_recall(
    cumulative_tp: Int[np.ndarray, " num_predictions"] | Float64[np.ndarray, " num_predictions"],
    cumulative_fp: Int[np.ndarray, " num_predictions"],
    total_gt: int,
) -> tuple[
    Float64[np.ndarray, " num_predictions"],
    Float64[np.ndarray, " num_predictions"],
]:
    denominator = cumulative_tp + cumulative_fp
    precision = np.divide(
        cumulative_tp,
        denominator,
        out=np.zeros_like(cumulative_tp, dtype=np.float64),
        where=denominator != 0.0,
    )
    recall = (
        cumulative_tp / float(total_gt)
        if total_gt > 0
        else np.zeros_like(cumulative_tp, dtype=np.float64)
    )
    return precision, recall


def _interpolated_ap(
    precision: Float64[np.ndarray, " num_predictions"],
    recall: Float64[np.ndarray, " num_predictions"],
    total_gt: int,
    min_recall: float = 0.1,
    min_precision: float = 0.1,
) -> float:
    # Without ground truth there is no recall, so the AP is undefined whatever was predicted.
    if total_gt == 0:
        return np.nan
    if precision.shape[0] == 0:
        return 0.0

    precision_envelope = np.maximum.accumulate(precision[::-1])[::-1]
    recall_grid = np.linspace(0.0, 1.0, 101)
    precision_interp = np.interp(recall_grid, recall, precision_envelope, right=0.0)
    first_index = int(round(100 * min_recall)) + 1
    filtered_precision = precision_interp[first_index:] - min_precision
    filtered_precision[filtered_precision < 0.0] = 0.0
    return float(np.mean(filtered_precision)) / (1.0 - min_precision)


def _f1_scores(
    precision: Float64[np.ndarray, " num_predictions"],
    recall: Float64[np.ndarray, " num_predictions"],
) -> Float64[np.ndarray, " num_predictions"]:
    denominator = precision + recall
    return np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.full_like(denominator, np.nan, dtype=np.float64),
        where=denominator != 0.0,
    )


def _max_f1_index(f1_scores: Float64[np.ndarray, " num_predictions"]) -> int:
    if f1_scores.shape[0] == 0 or np.all(np.isnan(f1_scores)):
        return -1
    return int(np.nanargmax(f1_scores))


def select_recall_tp_errors(curve: MatchCurve, recall_target: float) -> SelectedTpErrors:
    """Mean TP errors over the matches up to a recall target.

    Args:
        curve: Score-ordered match curve.
        recall_target: Recall level up to which matches are pooled.

    Returns:
        The mean TP errors over the selected matches.
    """
    effective_recall = (int(round(100 * recall_target)) + 1) / 100.0
    target_matches = int(np.floor(curve.total_gt * effective_recall))
    tp_indices = np.flatnonzero(curve.true_positive)[:target_matches]
    return _selected_error_values(curve, tp_indices)


def select_optimal_tp_errors(curve: MatchCurve, optimal_index: int) -> SelectedTpErrors:
    """Mean TP errors over the matches up to the optimal-F1 operating point.

    Args:
        curve: Score-ordered match curve.
        optimal_index: Index of the optimal-F1 operating point.

    Returns:
        The mean TP errors over the selected matches.
    """
    if optimal_index < 0:
        return _selected_error_values(curve, np.asarray([], dtype=np.int64))
    prefix_true_positive = curve.true_positive[: optimal_index + 1]
    tp_indices = np.flatnonzero(prefix_true_positive)
    return _selected_error_values(curve, tp_indices)


def _selected_error_values(
    curve: MatchCurve, tp_indices: Int64[np.ndarray, " num_selected"]
) -> SelectedTpErrors:
    errors = TpErrorSet(
        ate=_mean_or_one(curve.translation_error[tp_indices]),
        aoe=_mean_or_one(curve.orientation_error[tp_indices]),
        ase=_mean_or_one(curve.scale_error[tp_indices]),
        ave=_mean_or_one(curve.velocity_error[tp_indices]),
        aae=_mean_or_one(curve.attribute_error[tp_indices]),
    )
    return SelectedTpErrors(count=int(tp_indices.shape[0]), errors=errors)


def mean_tp_errors(error_sets: Sequence[TpErrorSet]) -> TpErrorSet:
    """Mean of each error across the given per-class error sets.

    Args:
        error_sets: Error sets selected per class.

    Returns:
        The mean of every error, NaN where no set holds a valid value.
    """
    return TpErrorSet(
        ate=mean_valid([errors.ate for errors in error_sets]),
        aoe=mean_valid([errors.aoe for errors in error_sets]),
        ase=mean_valid([errors.ase for errors in error_sets]),
        ave=mean_valid([errors.ave for errors in error_sets]),
        aae=mean_valid([errors.aae for errors in error_sets]),
    )


def nds(mean_ap: float, errors: TpErrorSet) -> float:
    """nuScenes detection score from mean AP and the mean TP errors.

    Args:
        mean_ap: Mean AP over classes and thresholds.
        errors: Mean TP errors.

    Returns:
        The detection score in ``[0, 1]``.
    """
    error_score = sum(max(0.0, 1.0 - value) for _, value in errors.named())
    return (5.0 * mean_ap + error_score) / 10.0


def _orientation_errors(
    pred_boxes: Float64[np.ndarray, "num_matches num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_matches num_gt_box_params"],
) -> Float64[np.ndarray, " num_matches"]:
    """Absolute yaw error wrapped to ``[0, pi]``, per matched pair."""
    diff = np.abs(pred_boxes[:, 6] - gt_boxes[:, 6])
    return np.abs((diff + pi) % (2.0 * pi) - pi)


def _heading_scores(
    orientation_errors: Float64[np.ndarray, " num_matches"],
) -> Float64[np.ndarray, " num_matches"]:
    return np.round(np.clip(1.0 - orientation_errors / pi, 0.0, 1.0), 10)


def _scale_errors(
    pred_boxes: Float64[np.ndarray, "num_matches num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_matches num_gt_box_params"],
) -> Float64[np.ndarray, " num_matches"]:
    """``1 - IoU`` of the aligned (center- and yaw-matched) 3D dimensions."""
    pred_dims = np.maximum(pred_boxes[:, 3:6], 0.0)
    gt_dims = np.maximum(gt_boxes[:, 3:6], 0.0)
    intersection = np.prod(np.minimum(pred_dims, gt_dims), axis=1)
    union = np.prod(pred_dims, axis=1) + np.prod(gt_dims, axis=1) - intersection
    errors = np.ones(pred_boxes.shape[0], dtype=np.float64)
    positive = union > 0.0
    errors[positive] = 1.0 - intersection[positive] / union[positive]
    return errors


def _velocity_errors(
    pred_boxes: Float64[np.ndarray, "num_matches num_pred_box_params"],
    gt_boxes: Float64[np.ndarray, "num_matches num_gt_box_params"],
) -> Float64[np.ndarray, " num_matches"]:
    if pred_boxes.shape[1] < 9 or gt_boxes.shape[1] < 9:
        return np.ones(pred_boxes.shape[0], dtype=np.float64)
    return np.linalg.norm(pred_boxes[:, 7:9] - gt_boxes[:, 7:9], axis=1)


def _mean_or_one(values: Float64[np.ndarray, " num_selected"]) -> float:
    valid = values[~np.isnan(values)]
    if valid.shape[0] == 0:
        return 1.0
    return float(np.mean(valid))


def mean_valid(values: list[float] | tuple[float, ...]) -> float:
    """Mean of the non-NaN values, or NaN when none are valid.

    Args:
        values: Values that may contain NaN.

    Returns:
        The mean of the valid values.
    """
    valid_values = [float(value) for value in values if not np.isnan(float(value))]
    if not valid_values:
        return np.nan
    return float(sum(valid_values) / len(valid_values))


class BoxCountsByLabel(NamedTuple):
    """Boxes per class label.

    Attributes:
        gt: Ground truth boxes.
        pred: Predicted boxes, the ones on ignored ground truth boxes included.
    """

    gt: Counter[int]
    pred: Counter[int]


class DetectionResults(ABC):
    """What a metric reads that does not need the boxes themselves.

    :class:`Detection3DState` answers from the boxes in memory,
    :class:`~autoware_ml.metrics.detection3d.stored_results.StoredDetectionResults` from the
    result files of every rank. An evaluation uses the files, so a metric reads nothing else.

    Attributes:
        class_names: Ordered class names for metric keys, or ``None`` to fall back to
            ``class_{label}`` tokens.
        match_cost: Cost the matching within the classes pairs boxes by.
    """

    class_names: tuple[str, ...] | None
    match_cost: MatchCost

    @property
    @abstractmethod
    def num_frames(self) -> int:
        """Frames of the slice, the ones without a box included."""

    @property
    @abstractmethod
    def num_ttc_frames(self) -> int:
        """Frames of the slice whose scene has the map the time-to-collision needs."""

    @abstractmethod
    def box_counts(self) -> BoxCountsByLabel:
        """Count the boxes of every label.

        Returns:
            The ground truth and the predicted boxes per label.
        """

    @abstractmethod
    def labels(self, full: bool) -> list[int]:
        """Class labels to report.

        Args:
            full: Report every configured class when true, otherwise only
                classes that actually have ground truth.

        Returns:
            The class indices to report.
        """

    @abstractmethod
    def scored_matches(self, label: int, threshold: float) -> ScoredMatches:
        """The score-ordered matches of a class at a threshold.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The matches, without the predictions on ignored boxes.
        """

    @abstractmethod
    def ap_metrics(self, label: int, threshold: float) -> ApMetrics:
        """AP and F1 summary of a class at a threshold.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The summary.
        """

    @abstractmethod
    def match_curve(self, label: int, threshold: float) -> MatchCurve:
        """The matches of :meth:`scored_matches` with their errors.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The match curve.
        """

    @abstractmethod
    def curve_metrics(self, label: int, threshold: float) -> CurveMetrics:
        """The summary of :meth:`ap_metrics` with the heading-aware AP.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The summary.
        """

    @abstractmethod
    def match_ttc(self, label: int, threshold: float) -> Float64[np.ndarray, " num_predictions"]:
        """Time-to-collision behind every prediction of :meth:`scored_matches`.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            Seconds to the collision of the matched ground truth box of a true positive, and of
            the prediction itself for a false positive.

        Raises:
            ValueError: If the suite has no collision provider.
        """

    @abstractmethod
    def box_ttc(self, label: int) -> BoxTtc:
        """Time-to-collision of every box of a class.

        Args:
            label: Class label.

        Returns:
            The time-to-collision, in the order of :meth:`class_agnostic_matches`.

        Raises:
            ValueError: If the suite has no collision provider.
        """

    @abstractmethod
    def class_agnostic_matches(self, label: int, threshold: float) -> ClassAgnosticMatches:
        """Outcome of the boxes of a class when the matching ignores the classes.

        The matching pairs boxes by center distance, whatever the cost of the suite.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The outcome of every prediction and ground truth box of the class.
        """


class _ClassAgnosticBoxes(NamedTuple):
    """The class-agnostic matches of every class, with the class of every box."""

    pred_labels: Int64[np.ndarray, " num_predictions"]
    gt_labels: Int64[np.ndarray, " num_gt_boxes"]
    matches: ClassAgnosticMatches

    @classmethod
    def from_samples(cls, samples: Sequence[Detection3DSample], threshold: float) -> Self:
        """Match the boxes of every frame regardless of their class."""
        centers = [
            tuple(
                boxes[:, :2].numpy().astype(np.float64)
                for boxes in (sample.pred_boxes, sample.gt_boxes, sample.ignored_gt_boxes)
            )
            for sample in samples
        ]
        pred_labels = torch.cat([sample.pred_labels for sample in samples]).numpy()
        gt_labels = torch.cat([sample.gt_labels for sample in samples]).numpy()
        scores = torch.cat([sample.pred_scores for sample in samples]).numpy().astype(np.float64)
        match = GreedyMatcher(
            [cost_center(pred, gt) for pred, gt, _ in centers],
            [cost_center(pred, ignored) for pred, _, ignored in centers],
            scores,
        ).match(threshold)
        claimed = match.matched_gt_index[match.is_tp]
        gt_matched_scores = np.full(len(gt_labels), np.nan)
        gt_matched_scores[claimed] = scores[match.is_tp]
        gt_matched_labels = np.full(len(gt_labels), -1, dtype=np.int64)
        gt_matched_labels[claimed] = pred_labels[match.is_tp]
        return cls(
            pred_labels,
            gt_labels,
            ClassAgnosticMatches(
                scores, ~match.is_tp & ~match.ignored, gt_matched_scores, gt_matched_labels
            ),
        )


@dataclass
class Detection3DState(DetectionResults):
    """Detection state in memory the suite hands to each metric.

    Attributes:
        samples: Per-frame samples (already GT-filtered, optionally range-clipped).
        class_names: Ordered class names for metric keys, or ``None`` to fall
            back to ``class_{label}`` tokens in every metric key.
        match_cost: Cost the matching pairs boxes by. Each metric asks for the match
            curves at whatever thresholds it needs.
    """

    samples: list[Detection3DSample]
    class_names: tuple[str, ...] | None
    match_cost: MatchCost = MatchCost.CENTER
    _curve_cache: dict[tuple[int, float], MatchCurve] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # Prepared per-label boxes (masking, NumPy conversion, cost matrices) are
    # threshold-independent, so they are built once per label (PreparedLabel)
    # and every threshold's matching reuses them.
    _label_cache: dict[int, PreparedLabel] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _labels_cache: dict[bool, list[int]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _metrics_cache: dict[tuple[int, float], CurveMetrics] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _class_agnostic_cache: dict[float, _ClassAgnosticBoxes] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def num_frames(self) -> int:
        """Frames of the slice, the ones without a box included."""
        return len(self.samples)

    @property
    def num_ttc_frames(self) -> int:
        """Frames of the slice whose scene has the map the time-to-collision needs."""
        return sum(sample.ttc_covered for sample in self.samples)

    def box_counts(self) -> BoxCountsByLabel:
        """Count the boxes of every label.

        Returns:
            The ground truth and the predicted boxes per label.
        """
        counts = BoxCountsByLabel(Counter(), Counter())
        for sample in self.samples:
            counts.gt.update(sample.gt_labels.tolist())
            counts.pred.update(sample.pred_labels.tolist())
        return counts

    def scored_matches(self, label: int, threshold: float) -> ScoredMatches:
        """The match curve of a class and threshold, see :meth:`match_curve`.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The memoized match curve.
        """
        return self.match_curve(label, threshold)

    def ap_metrics(self, label: int, threshold: float) -> ApMetrics:
        """The summary of a class and threshold, see :meth:`curve_metrics`.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The memoized curve summary.
        """
        return self.curve_metrics(label, threshold)

    def labels(self, full: bool) -> list[int]:
        """Class labels to report, memoized because every component asks.

        Args:
            full: Report every configured class when true, otherwise only
                classes that actually have ground truth.

        Returns:
            The class indices to report.
        """
        cached = self._labels_cache.get(bool(full))
        if cached is None:
            cached = labels_to_evaluate(self.samples, self.class_names if full else None)
            self._labels_cache[bool(full)] = cached
        return cached

    def curve_metrics(self, label: int, threshold: float) -> CurveMetrics:
        """AP/APH/F1 summary of a match curve, memoized like the curve itself.

        Several components read the same summary (mAP, APH, NDS, TP errors), so
        the cumulative passes over every prediction of the class run once here.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The memoized curve summary.
        """
        key = (label, float(threshold))
        metrics = self._metrics_cache.get(key)
        if metrics is None:
            metrics = curve_metrics(self.match_curve(label, threshold))
            self._metrics_cache[key] = metrics
        return metrics

    def match_curve(self, label: int, threshold: float) -> MatchCurve:
        """Return the score-ordered match curve for a class and threshold.

        Memoized, so the matching runs once per ``(label, threshold)`` and is
        shared by every metric that asks for it.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The memoized match curve.
        """
        key = (label, float(threshold))
        curve = self._curve_cache.get(key)
        if curve is None:
            curve = self._prepared(label).match(threshold)
            self._curve_cache[key] = curve
        return curve

    def match_ttc(self, label: int, threshold: float) -> Float64[np.ndarray, " num_predictions"]:
        """Time-to-collision behind every prediction of a match curve.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            Seconds to the collision of the matched ground truth box of a true positive, and of
            the prediction itself for a false positive.

        Raises:
            ValueError: If the suite has no collision provider.
        """
        if any(sample.pred_ttc is None for sample in self.samples):
            raise ValueError(MISSING_TTC)
        return self._prepared(label).match_ttc(threshold)

    def box_ttc(self, label: int) -> BoxTtc:
        """Time-to-collision of every box of a class.

        Args:
            label: Class label.

        Returns:
            The time-to-collision, frame after frame.

        Raises:
            ValueError: If the suite has no collision provider.
        """
        pred, gt = [np.zeros(0)], [np.zeros(0)]
        for sample in self.samples:
            ttc = sample_ttc(sample)
            pred.append(ttc.pred[(sample.pred_labels == label).numpy()])
            gt.append(ttc.gt[(sample.gt_labels == label).numpy()])
        return BoxTtc(np.concatenate(pred), np.concatenate(gt))

    def class_agnostic_matches(self, label: int, threshold: float) -> ClassAgnosticMatches:
        """Outcome of the boxes of a class when the matching ignores the classes.

        Args:
            label: Class label.
            threshold: Match threshold in meters.

        Returns:
            The outcome of every prediction and ground truth box of the class, frame after frame.
        """
        boxes = self._class_agnostic_cache.get(float(threshold))
        if boxes is None:
            boxes = _ClassAgnosticBoxes.from_samples(self.samples, threshold)
            self._class_agnostic_cache[float(threshold)] = boxes
        pred, gt = boxes.pred_labels == label, boxes.gt_labels == label
        matches = boxes.matches
        return ClassAgnosticMatches(
            matches.pred_scores[pred],
            matches.pred_false_positive[pred],
            matches.gt_matched_scores[gt],
            matches.gt_matched_labels[gt],
        )

    def _prepared(self, label: int) -> PreparedLabel:
        """The boxes of a class, prepared once for every threshold."""
        prepared = self._label_cache.get(label)
        if prepared is None:
            prepared = PreparedLabel(self.samples, label, cost_function(self.match_cost))
            self._label_cache[label] = prepared
        return prepared
