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


"""Tests for the tables of the result files that hold detections."""

from __future__ import annotations

import unittest

from autoware_ml.metrics.detection3d.schemas import DetectionMatchesTable


class TestDetectionMatchesTable(unittest.TestCase):
    """One table holds the match columns of every suite."""

    def test_merge_holds_the_columns_of_both_suites(self) -> None:
        """
        Input: the tables of two suites that share the threshold 2 m, one reads the errors there
          and the time-to-collision, the other matches without the classes.
        Expected: every column of either, the thresholds ascending and once each.
        """
        first = DetectionMatchesTable(thresholds=(2.0, 4.0), error_thresholds=(2.0,), ttc=True)
        second = DetectionMatchesTable(thresholds=(0.5, 2.0), class_agnostic_thresholds=(1.0,))
        merged = first.merge(second)

        self.assertEqual(
            merged,
            DetectionMatchesTable(
                thresholds=(0.5, 2.0, 4.0),
                error_thresholds=(2.0,),
                class_agnostic_thresholds=(1.0,),
                ttc=True,
            ),
        )
        self.assertEqual(
            set(merged.schema().names), set(first.schema().names) | set(second.schema().names)
        )


if __name__ == "__main__":
    unittest.main()
