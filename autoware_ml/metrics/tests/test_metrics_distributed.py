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

"""Tests that a suite refuses to compute its metrics in memory on one of several ranks."""

import unittest

from autoware_ml.metrics.base import EvalStage, MetricSuite
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.segmentation3d.frame_count import FrameCount
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d.point_cloud import Segmentation3DPointCloudMetricSuite
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.tracking3d.mota import Mota
from autoware_ml.metrics.tracking3d.suite import TrackingMetricSuite
from autoware_ml.utils.tests.distributed_fixtures import GLOO_AVAILABLE, spawn_gloo_workers


def _suites() -> list[MetricSuite]:
    """One suite of every kind."""
    return [
        Detection3DMetricSuite(components=[MeanAP()]),
        TrackingMetricSuite(
            components=[Mota()], class_names=("car",), score_threshold=0.5, min_observed_points=1
        ),
        Segmentation3DConfusionMatrixMetricSuite(components=[IoU()], num_classes=2),
        Segmentation3DPointCloudMetricSuite(components=[FrameCount()], num_classes=2),
    ]


def _check_refusal(rank: int, world_size: int) -> None:
    """Check on one rank that no suite reports its own frames as the result."""
    case = unittest.TestCase()
    for suite in _suites():
        with case.assertRaisesRegex(RuntimeError, "holds the frames of one rank"):
            suite.result(EvalStage.TEST)


class TestResultOnSeveralRanks(unittest.TestCase):
    """The ranks exchange their results through the result files only."""

    @unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
    def test_the_result_in_memory_is_refused(self) -> None:
        """
        Input: every suite on each of two ranks.
        Expected: RuntimeError, the metrics of one rank are not those of the evaluation.
        """
        spawn_gloo_workers(_check_refusal, world_size=2)


if __name__ == "__main__":
    unittest.main()
