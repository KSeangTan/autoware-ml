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

"""Unit tests for the metric suites and the validation folders of the eval mixin."""

import tempfile
import unittest
from pathlib import Path

from autoware_ml.metrics.base import EvalStage, MetricSuite
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_mixin import MetricEvalMixin
from autoware_ml.metrics.eval_output import MetricRequirements


_LOGGER = "autoware_ml.metrics.eval_mixin"


class _Host(MetricEvalMixin):
    """The mixin on its own, without a Lightning module around it."""


class _MemorySuite(MetricSuite[None]):
    """A suite that writes no result files."""

    prefix = "memory"

    def update(self, eval_output) -> None:
        """Keep nothing."""

    def state_for(self, metric_range, metric_filter) -> None:
        """Give no state."""

    def requirements(self) -> MetricRequirements:
        """Need nothing."""
        return MetricRequirements()


def _suites() -> list[Detection3DMetricSuite]:
    return [Detection3DMetricSuite(components=[MeanAP(thresholds=(0.5,))])]


class TestMetricSuitesArgument(unittest.TestCase):
    """The metric_suites argument, and metrics as its deprecated name."""

    def test_suites_attach_without_a_warning(self) -> None:
        """Test that suites passed as metric_suites attach without a warning.

        Input: one detection suite passed as ``metric_suites``.
        Expected: the suite is attached for validation and test, and nothing is logged.
        Check: one suite with the det3d prefix at each stage, no log record.
        """
        with self.assertNoLogs(_LOGGER):
            host = _Host(metric_suites=_suites())

        for stage in (EvalStage.VAL, EvalStage.TEST):
            self.assertEqual([suite.prefix for suite in host._stage_suites(stage)], ["det3d"])

    def test_metrics_still_attach_with_a_logged_warning(self) -> None:
        """Test that suites under the deprecated name metrics attach with a warning.

        Input: the same suite passed under the deprecated name ``metrics``.
        Expected: it is attached exactly as under ``metric_suites``, and a logged warning names
        the new key, so a config that still uses the old one shows up in the run's output.
        Check: one suite with the det3d prefix at each stage, and the warning record.
        """
        with self.assertLogs(_LOGGER, level="WARNING") as logs:
            host = _Host(metrics=_suites())

        self.assertEqual(len(logs.records), 1)
        self.assertIn("`metric_suites`", logs.records[0].getMessage())

        for stage in (EvalStage.VAL, EvalStage.TEST):
            self.assertEqual([suite.prefix for suite in host._stage_suites(stage)], ["det3d"])

    def test_both_names_at_once_are_refused(self) -> None:
        """Test that passing both metric_suites and metrics is refused.

        Input: suites passed as both ``metric_suites`` and ``metrics``.
        Expected: the model refuses to pick one, so a config cannot silently drop a list.
        Check: ValueError naming both arguments.
        """
        with self.assertRaisesRegex(ValueError, r"`metric_suites` and `metrics`"):
            _Host(metric_suites=_suites(), metrics=_suites())

    def test_no_suites_attach_nothing(self) -> None:
        """Test that a model without suites attaches none and logs nothing.

        Input: neither name given.
        Expected: no suite is attached at any stage, and nothing is logged.
        Check: empty suite lists at validation and test, no log record.
        """
        with self.assertNoLogs(_LOGGER):
            host = _Host()

        for stage in (EvalStage.VAL, EvalStage.TEST):
            self.assertEqual(len(host._stage_suites(stage)), 0)

    def test_a_suite_without_result_files_is_refused(self) -> None:
        """
        Input: a suite that derives from MetricSuite alone.
        Expected: TypeError naming the suite and the class to derive from.
        """
        with self.assertRaisesRegex(TypeError, "_MemorySuite .*StoredResultSuite"):
            _Host(metric_suites=[_MemorySuite(components=[])])


class TestValidationFolderRetention(unittest.TestCase):
    """Which validation folders are deleted."""

    def test_best_and_latest_validations_are_kept(self) -> None:
        """
        Input: validations at steps 10 to 40 of which step 20 was the best, a sanity check, a test
            folder and a file of the user.
        Expected: steps 20 and 40, the test folder and the file stay.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        host = _Host()
        for name in ("sanity_step_0", "test_step_0", "notes_step_1"):
            (root / name).mkdir()
        for step in (10, 20, 30, 40):
            folder = root / f"val_step_{step}"
            folder.mkdir()
            host._prune_validation_folders(folder, ["val/mAP"] if step == 20 else [])
        self.assertEqual(
            sorted(path.name for path in root.iterdir()),
            ["best.json", "notes_step_1", "test_step_0", "val_step_20", "val_step_40"],
        )


if __name__ == "__main__":
    unittest.main()
