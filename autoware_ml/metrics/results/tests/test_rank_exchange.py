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

"""Tests for the steps the ranks of an evaluation take together, on gloo process groups."""

from __future__ import annotations

import time
import unittest
from datetime import timedelta

from autoware_ml.metrics.results.rank_exchange import RankExchange
from autoware_ml.utils.tests.distributed_fixtures import GLOO_AVAILABLE, spawn_gloo_workers

_TIMEOUT = timedelta(seconds=60)


def _fail() -> None:
    raise ValueError("disk full")


def _check_outcomes(rank: int, world_size: int) -> None:
    """Every rank gets the result of rank 0, and the failure of any rank."""
    case = unittest.TestCase()
    exchange = RankExchange(_TIMEOUT)

    case.assertEqual(exchange.on_rank_zero(lambda: f"computed on {rank}"), "computed on 0")

    # The rank that failed raises its own error, the others name it
    error, message = (
        (ValueError, "disk full") if rank == 1 else (RuntimeError, "rank 1: .*disk full")
    )
    with case.assertRaisesRegex(error, message):
        exchange.on_every_rank(_fail if rank == 1 else lambda: None)
    error, message = (
        (ValueError, "disk full") if rank == 0 else (RuntimeError, "rank 0: .*disk full")
    )
    with case.assertRaisesRegex(error, message):
        exchange.on_rank_zero(_fail)

    # A failure leaves the group usable
    exchange.on_every_rank(lambda: None)


def _check_timeout(rank: int, world_size: int) -> None:
    """Rank 1 takes longer than the configured timeout, the process group allows 30 minutes."""
    case = unittest.TestCase()
    exchange = RankExchange(timedelta(seconds=1))
    start = time.monotonic()
    if rank == 0:
        with case.assertRaisesRegex(RuntimeError, r"(?i)rank"):
            exchange.on_every_rank(lambda: None)
        case.assertLess(time.monotonic() - start, 10.0)
    else:
        with case.assertRaises(RuntimeError):
            exchange.on_every_rank(lambda: time.sleep(4.0))


@unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
class TestRankExchange(unittest.TestCase):
    """Results and failures reach every rank."""

    def test_results_and_failures_reach_every_rank(self) -> None:
        """
        Input: three ranks, a step that fails on rank 1, and a step that fails on rank 0.
        Expected: every rank gets the result of rank 0, every failure is raised on every rank
            with its message, and no rank waits for the timeout.
        """
        spawn_gloo_workers(_check_outcomes, world_size=3)

    def test_the_configured_timeout_ends_the_wait(self) -> None:
        """
        Input: a timeout of one second and a rank that takes four.
        Expected: the waiting rank raises after the configured timeout.
        """
        spawn_gloo_workers(_check_timeout, world_size=2)


class TestSingleProcess(unittest.TestCase):
    """Without a process group the steps just run."""

    def test_steps_run_without_a_process_group(self) -> None:
        """
        Input: no process group, a step with a result and a failing step.
        Expected: the result comes back and the failure is raised unchanged.
        """
        exchange = RankExchange(_TIMEOUT)
        self.assertEqual((exchange.rank, exchange.world_size), (0, 1))
        self.assertEqual(exchange.on_rank_zero(lambda: 3), 3)
        with self.assertRaisesRegex(ValueError, "disk full"):
            exchange.on_every_rank(_fail)


if __name__ == "__main__":
    unittest.main()
