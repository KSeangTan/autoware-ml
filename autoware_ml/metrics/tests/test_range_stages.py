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

"""Unit tests for the stages a range window is reported at."""

from __future__ import annotations

import unittest

import torch

from autoware_ml.metrics.base import EvalStage, MetricRange
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    prediction,
)


class TestRangeStages(unittest.TestCase):
    """A range reports only at its own stages."""

    def range_suffixes(self, stage: EvalStage) -> set[str]:
        """Range suffixes a suite with an all-stage and a test-only range reports at a stage."""
        suite = Detection3DMetricSuite(
            components=[MeanAP(thresholds=(1.0,))],
            class_names=("car",),
            ranges=(
                MetricRange("near", 0.0, 50.0),
                MetricRange("all", 0.0, 121.0, stages=["test"]),
            ),
        )
        suite.bind_stage(stage)
        boxes = torch.tensor([[1.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]])
        label = torch.tensor([0])
        suite.update(
            detection_eval_output(
                [detection_frame(prediction(boxes, torch.tensor([0.9]), label), boxes, label)]
            )
        )
        return {key.range_suffix for key in suite.result(stage).metric_names()}

    def test_range_is_left_out_of_the_other_stages(self) -> None:
        """
        Input: one range of every stage and one test-only range.
        Expected: validation reports the unclipped metrics and the first range, test reports both.
        """
        self.assertEqual(self.range_suffixes(EvalStage.VAL), {"", "0m_50m"})
        self.assertEqual(self.range_suffixes(EvalStage.TEST), {"", "0m_50m", "0m_121m"})

    def test_bad_stages_are_refused(self) -> None:
        """
        Input: a range at an unknown stage, and one at no stage.
        Expected: both raise a ValueError when the config is built.
        """
        with self.assertRaises(ValueError):
            MetricRange("typo", 0.0, 50.0, stages=["validation"])
        with self.assertRaisesRegex(ValueError, "no stage"):
            MetricRange("none", 0.0, 50.0, stages=[])


if __name__ == "__main__":
    unittest.main()
