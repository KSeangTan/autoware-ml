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

"""Unit tests for running work in a process of its own."""

import logging
import os
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

from autoware_ml.utils.own_process import run_in_own_process

logger = logging.getLogger(__name__)

# Set by a test after the import, like the settings a launcher changes
_setting = "imported"


def _log_index(index: int) -> int:
    """Log from a worker of the pool and return its process ID."""
    logger.info(f"worker task {index}")
    return os.getpid()


def _run_pool() -> tuple[int, set[int]]:
    """Return the ID of the current process and those of the workers of a pool it starts."""
    with ProcessPoolExecutor(max_workers=2) as executor:
        return os.getpid(), set(executor.map(_log_index, range(4)))


def _read_setting() -> str:
    """Return the setting the current process holds."""
    return _setting


def _fail() -> None:
    """Raise an error."""
    raise ValueError("no records")


class TestRunInOwnProcess(unittest.TestCase):
    """Tests of :func:`run_in_own_process`."""

    def test_the_function_can_start_a_worker_pool(self) -> None:
        """
        Input: a function mapping four logging tasks over a pool of its own.
        Expected: the function runs outside this process, its workers outside both, and the
        log records of the workers reach the log file this process has set up.
        """
        with tempfile.TemporaryDirectory() as directory:
            log_file = Path(directory) / "run.log"
            handler = logging.FileHandler(log_file)
            self.addCleanup(handler.close)
            self.addCleanup(logger.removeHandler, handler)
            self.addCleanup(logger.setLevel, logger.level)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)

            process, workers = run_in_own_process(_run_pool)
            lines = log_file.read_text().splitlines()

        self.assertNotEqual(process, os.getpid())
        self.assertTrue(workers.isdisjoint({process, os.getpid()}))
        self.assertEqual(sorted(lines), [f"worker task {index}" for index in range(4)])

    def test_the_function_keeps_what_the_caller_has_set_up(self) -> None:
        """
        Input: a function reading a module setting this process changed after the import.
        Expected: the function reads the changed value, as the module is not imported again.
        """
        with mock.patch(f"{__name__}._setting", "changed"):
            self.assertEqual(run_in_own_process(_read_setting), "changed")

    def test_an_error_reaches_the_caller(self) -> None:
        """
        Input: a function raising a ValueError.
        Expected: the same error is raised in this process.
        """
        with self.assertRaisesRegex(ValueError, "no records"):
            run_in_own_process(_fail)


if __name__ == "__main__":
    unittest.main()
