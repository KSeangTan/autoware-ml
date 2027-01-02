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

"""Critical FP / FN over the ego reachable set.

The two counts are reported separately because they mean different things: a
false positive in ego's path causes phantom braking, a false negative in ego's
path means driving toward something nobody saw. "In ego's path" is the one
reachability model: an object is critical
when it can collide with ego within the horizon, i.e. its per-box TTC (computed
by the suite's collision provider, which caps finite values at its horizon) is
finite. Both are reported as a function of the confidence threshold, because
release engineering picks a threshold and needs to know whether any threshold is
acceptable on both axes at once.

Matching is class-agnostic (a box detected where an object is avoids both a
phantom and a miss), and only the unmatched boxes that are critical are counted.
Frames whose scene has no lanelet map carry no TTC and are excluded from the
per-frame denominator (the suite logs that coverage).
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from autoware_ml.metrics.base import EvalStage, Metric, number_token
from autoware_ml.metrics.detection3d.matching import DetectionResults
from autoware_ml.metrics.detection3d.naming import label_metric_name
from autoware_ml.metrics.detection3d.structures import DEFAULT_TP_THRESHOLD
from autoware_ml.metrics.report import MetricReport


class CriticalFPFN(Metric[DetectionResults]):
    """Per-frame false positives / negatives in the ego reachable set, per confidence."""

    reads_stored_results = True
    needs_ttc = True

    def __init__(
        self,
        confidences: tuple[float, ...] = (0.3, 0.5),
        match_threshold: float = DEFAULT_TP_THRESHOLD,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter=None,
    ) -> None:
        """Validate the confidence operating points and the match threshold.

        Args:
            confidences: Score floors in ``[0, 1]``, the FP and FN counts are reported at each.
            match_threshold: Class-agnostic center-distance match threshold in meters.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.confidences = tuple(float(c) for c in confidences)
        self.match_threshold = float(match_threshold)
        self.class_agnostic_thresholds = (self.match_threshold,)
        if not self.confidences or any(not 0.0 <= c <= 1.0 for c in self.confidences):
            raise ValueError("confidences must name at least one score floor in [0, 1].")
        if self.match_threshold <= 0.0:
            raise ValueError("match_threshold must be > 0.")
        # Predictions below the lowest operating point are never counted here, so
        # the suite does not have to propagate them.
        self.ttc_score_floor = min(self.confidences)

    def evaluate(self, state: DetectionResults, stage: EvalStage) -> MetricReport:
        """Count critical FP / FN (finite TTC) at each confidence threshold.

        Args:
            state: Detection state for one (filter, range) bucket.
            stage: Evaluation stage being reported.

        Returns:
            This metric's report.
        """
        fp_class: Counter[tuple[float, int]] = Counter()
        fn_class: Counter[tuple[float, int]] = Counter()
        box_counts = state.box_counts()
        # A label outside the class names is part of the totals
        for label in sorted(box_counts.gt.keys() | box_counts.pred.keys()):
            matches = state.class_agnostic_matches(label, self.match_threshold)
            ttc = state.box_ttc(label)
            for conf in self.confidences:
                kept = matches.pred_scores >= conf
                if np.isnan(ttc.pred[kept]).any():
                    raise ValueError(
                        "prediction TTC is missing at this confidence: the suite skipped it "
                        "below its score floor, which must be the lowest confidence read here."
                    )
                # Critical false positives: unmatched in-path predictions on no ignored box.
                false_positive = kept & matches.pred_false_positive & np.isfinite(ttc.pred)
                # Critical false negatives: in-path ground truth no kept prediction matches.
                false_negative = ~(matches.gt_matched_scores >= conf) & np.isfinite(ttc.gt)
                fp_class[(conf, label)] = int(false_positive.sum())
                fn_class[(conf, label)] = int(false_negative.sum())
        fp_total, fn_total = (
            {
                conf: sum(count for (at, _), count in counts.items() if at == conf)
                for conf in self.confidences
            }
            for counts in (fp_class, fn_class)
        )

        # No covered frame means the slice has no basis: report NaN, never a
        # fake zero (a dataset without maps would otherwise look perfectly safe).
        denominator = state.num_ttc_frames or float("nan")
        report = MetricReport()
        # A confidence is not a distance, so it gets its own token, never the metre suffix.
        for conf in self.confidences:
            token = f"conf{number_token(conf)}"
            report.record(f"critical_fp_{token}", fp_total[conf] / denominator)
            report.record(f"critical_fn_{token}", fn_total[conf] / denominator)
        if stage is EvalStage.TEST:
            for label in state.labels(full=True):
                name = label_metric_name(label, state.class_names)
                for conf in self.confidences:
                    token = f"conf{number_token(conf)}"
                    report.record(
                        f"critical_fp_{name}_{token}", fp_class[(conf, label)] / denominator
                    )
                    report.record(
                        f"critical_fn_{name}_{token}", fn_class[(conf, label)] / denominator
                    )
        return report
