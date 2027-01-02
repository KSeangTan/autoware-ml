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

"""Detection confusion matrix (matched detections only).

Class-agnostic greedy center-distance matching pairs each prediction to its
nearest unclaimed ground-truth box within ``match_threshold``, and every matched
pair adds one to ``confusion[true_class, pred_class]``. Predictions below
``min_score`` and unmatched boxes are dropped: this is the label-confusion view
among detections that did match (a car predicted where a truck stands lands off
the diagonal), not a recall matrix. In a grouped suite the state's labels are
already folded, so the matrix is over behaviour groups with no change here.
"""

from __future__ import annotations

import numpy as np

from autoware_ml.metrics.base import EvalStage, Metric, MetricFilter
from autoware_ml.metrics.confusion_report import confusion_cells
from autoware_ml.metrics.detection3d.matching import DetectionResults
from autoware_ml.metrics.detection3d.structures import DEFAULT_TP_THRESHOLD
from autoware_ml.metrics.report import MetricReport
from autoware_ml.types.metrics import MatchCost


class ConfusionMatrix(Metric[DetectionResults]):
    """True vs. predicted class counts over class-agnostically matched detections."""

    reads_stored_results = True

    def __init__(
        self,
        match_threshold: float = DEFAULT_TP_THRESHOLD,
        min_score: float = 0.1,
        stages: tuple[str, ...] | list[str] = ("test",),
        filter: MetricFilter | None = None,
    ) -> None:
        """Validate the score floor.

        Args:
            match_threshold: Class-agnostic center-distance match threshold in meters.
            min_score: Reporting floor, predictions below it never enter the matrix.
            stages: Stage names this metric reports for, as in :class:`Metric`.
            filter: Optional selection axis, as in :class:`Metric`.
        """
        super().__init__(stages, filter=filter)
        self.match_threshold = float(match_threshold)
        self.class_agnostic_thresholds = (self.match_threshold,)
        self.min_score = float(min_score)
        if not 0.0 <= self.min_score <= 1.0:
            raise ValueError("min_score must be in [0, 1].")

    def evaluate(self, state: DetectionResults, stage: EvalStage) -> MetricReport:
        """Accumulate matched (true, predicted) label pairs into a confusion matrix.

        Args:
            state: Detection state for one (filter, range) bucket.
            stage: Evaluation stage being reported.

        Returns:
            This metric's report.
        """
        if state.class_names is None:
            raise ValueError("ConfusionMatrix needs class_names to label its cells.")
        if state.match_cost is not MatchCost.CENTER:
            raise ValueError(
                "ConfusionMatrix matches class-agnostically by center distance, a suite "
                f"configured with match_cost={state.match_cost.value!r} would report matched "
                "pairs inconsistent with its AP family."
            )
        num_classes = len(state.class_names)
        matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
        for true_label in sorted(state.box_counts().gt):
            matches = state.class_agnostic_matches(true_label, self.match_threshold)
            # The near-zero-score FP tail no consumer ever sees must not fill the off-diagonal
            # cells, so only the matches above the reporting floor count.
            pred_labels = matches.gt_matched_labels[matches.gt_matched_scores >= self.min_score]
            if not pred_labels.shape[0]:
                continue
            if min(true_label, pred_labels.min()) < 0 or (
                max(true_label, pred_labels.max()) >= num_classes
            ):
                raise ValueError(
                    "matched labels outside the configured class range, a folding or "
                    "configuration bug upstream."
                )
            matrix[true_label] += np.bincount(pred_labels, minlength=num_classes)
        return confusion_cells(matrix, state.class_names)
