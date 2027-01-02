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

"""Collision-risk-weighted mAP.

Every object's contribution to precision and recall is weighted by ``w =
e^(-decay * TTC)``, with TTC the reachability time-to-collision to ego computed
once per frame by the suite's collision provider: each agent and ego are
propagated at their class max speed, and TTC is the first time their reachable
sets overlap. An object that cannot be reached within the horizon has TTC = inf
and weight 0, so scenery off the drivable area or an object parked beyond the
horizon buys no score, while an imminent in-path object dominates it. A lead at
matched speed is not one of those: it may brake, so it keeps a small TTC and a
high weight.

The matches are the ones of the unweighted mAP, only the precision and recall
accumulation is weighted. Reported alongside the unweighted mAP, never
instead.
"""

from __future__ import annotations

from math import fsum, isfinite

from autoware_ml.metrics.base import EvalStage, Metric
from autoware_ml.metrics.detection3d.criticality import weighted_average_precision
from autoware_ml.metrics.detection3d.matching import DetectionResults, mean_valid
from autoware_ml.metrics.detection3d.naming import label_metric_name
from autoware_ml.metrics.detection3d.structures import DEFAULT_MATCH_THRESHOLDS
from autoware_ml.metrics.geometry.reachability import collision_weights
from autoware_ml.metrics.report import MetricReport


class CollisionWeightedMeanAP(Metric[DetectionResults]):
    """Class-mean AP with each object weighted by its reachability collision risk."""

    reads_stored_results = True
    needs_ttc = True

    def __init__(
        self,
        thresholds: tuple[float, ...] = DEFAULT_MATCH_THRESHOLDS,
        decay: float = 0.5,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the match thresholds and the risk decay.

        Args:
            thresholds: Center-distance match thresholds in meters, the weighted AP is averaged
                over them.
            decay: Exponential risk decay per second of TTC, finite and non-negative.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.thresholds = tuple(float(threshold) for threshold in thresholds)
        self.decay = float(decay)
        if not self.thresholds or any(threshold <= 0.0 for threshold in self.thresholds):
            raise ValueError("thresholds must name at least one distance > 0.")
        self.match_thresholds = self.thresholds
        if not isfinite(self.decay) or self.decay < 0.0:
            raise ValueError("decay must be a finite value >= 0.")

    def evaluate(self, state: DetectionResults, stage: EvalStage) -> MetricReport:
        """Weighted AP per class, averaged over thresholds, then over classes.

        Args:
            state: Detection results of one slice and range window.
            stage: Evaluation stage being reported.

        Returns:
            This metric's report.
        """
        per_class = {label: self._weighted_ap(state, label) for label in state.labels(full=True)}
        report = MetricReport()
        report.record("cw_mAP", mean_valid(list(per_class.values())))
        if stage is EvalStage.TEST:
            for label, value in per_class.items():
                report.record(f"cw_mAP_{label_metric_name(label, state.class_names)}", value)
        return report

    def _weighted_ap(self, state: DetectionResults, label: int) -> float:
        """Weighted AP of one class, averaged over the thresholds.

        A true positive weighs as much as its ground truth box, a false positive as much as
        itself. The boxes of a frame without a map weigh nothing.
        """
        # Exactly rounded, so the sum does not depend on the order of the boxes
        total_gt_weight = fsum(collision_weights(state.box_ttc(label).gt, self.decay))
        aps = []
        for threshold in self.thresholds:
            matches = state.scored_matches(label, threshold)
            weights = collision_weights(state.match_ttc(label, threshold), self.decay)
            aps.append(
                weighted_average_precision(
                    weights, matches.true_positive, matches.scores, total_gt_weight
                )
            )
        return mean_valid(aps)
