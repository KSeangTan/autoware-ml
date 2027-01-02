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

"""Multi-object tracking accuracy and precision of a temporal 3D detector (CLEAR MOT)."""

from __future__ import annotations

import math

import numpy as np

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.tracking3d.results import TrackingMetric, TrackingResults
from autoware_ml.metrics.tracking3d.structures import ClearMotCounts
from autoware_ml.utils.arithmetic import safe_division


class Mota(TrackingMetric):
    """MOTA, MOTP and ID switches overall and per class, fragmentations overall.

    MOTP is the mean BEV center distance of the matches in meters. A metric is NaN where the count
    it divides by is zero.
    """

    needs_score_sweep = True

    def evaluate(self, state: TrackingResults, stage: EvalStage) -> MetricReport:
        """Report the CLEAR MOT metrics from the counts of every class.

        Args:
            state: Tracking results of every stream.
            stage: Evaluation stage being reported.

        Returns:
            The tracking report.
        """
        counts = state.clear_mot_counts(state.score_threshold)
        report = MetricReport()
        totals = ClearMotCounts.total(counts.values())
        for label, label_counts in counts.items():
            if label_counts.num_gt > 0:
                name = state.class_names[label]
                report.record(f"mota_{name}", label_counts.mota)
                report.record(f"motp_{name}", label_counts.motp)
                report.record(f"id_switches_{name}", float(label_counts.id_switches))
        mota = totals.mota
        report.record("mota", mota)
        report.record("motp", totals.motp)
        report.record("recall", totals.recall)
        report.record("precision", totals.precision)
        report.record("id_switches", float(totals.id_switches))
        report.record("fragmentations", float(totals.fragmentations))
        report.record(
            "id_switches_per_gt_track", safe_division(totals.id_switches, totals.num_gt_tracks)
        )
        report.record("num_gt", float(totals.num_gt))
        # Best MOTA over the sweep, independent of the score calibration
        sweep = {
            threshold: ClearMotCounts.total(state.clear_mot_counts(threshold).values()).mota
            for threshold in state.sweep_score_thresholds
        }
        sweep[state.score_threshold] = mota
        best_threshold = max(
            sweep, key=lambda threshold: np.nan_to_num(sweep[threshold], nan=-np.inf)
        )
        report.record("mota_best", sweep[best_threshold])
        report.record(
            "mota_best_score_threshold",
            math.nan if math.isnan(sweep[best_threshold]) else best_threshold,
        )
        return report
