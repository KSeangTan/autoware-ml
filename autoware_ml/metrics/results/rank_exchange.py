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

"""Steps the ranks of an evaluation take together, with a timeout of their own."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import TypeVar

import torch.distributed as dist

T = TypeVar("T")


class RankExchange:
    """Runs a step on every rank, or on rank 0 for every rank, and shares its failure.

    A rank that fails on its own would leave the others waiting until the timeout. Here every
    rank learns the outcome of the step and raises with the message of the rank that failed.

    The ranks wait in a gloo process group of their own. Its timeout therefore covers the metrics
    of rank 0, and the timeout of the training collectives keeps catching a hanging training.
    Without a process group the single rank just runs the step.
    """

    def __init__(self, timeout: timedelta) -> None:
        """Create the process group. Every rank has to do so at the same point.

        Args:
            timeout: Longest time a rank waits for the others in one step.
        """
        self.timeout = timeout
        is_distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if is_distributed else 0
        self.world_size = dist.get_world_size() if is_distributed else 1
        self._group = (
            dist.new_group(backend="gloo", timeout=timeout) if self.world_size > 1 else None
        )

    def on_every_rank(self, step: Callable[[], None]) -> None:
        """Run a step on every rank and wait until all have finished it.

        Args:
            step: The step of this rank.

        Raises:
            RuntimeError: If the step failed on another rank, or if a rank did not finish it
                within the timeout.
        """
        if self._group is None:
            step()
            return
        failure = None
        try:
            step()
        except Exception as error:
            failure = error
        # Names the ranks that are missing, all_gather_object alone would only time out
        dist.monitored_barrier(self._group, timeout=self.timeout, wait_all_ranks=True)
        messages: list[str | None] = [None] * self.world_size
        dist.all_gather_object(messages, _describe(failure), group=self._group)
        self._raise_failure(failure, messages)

    def on_rank_zero(self, step: Callable[[], T]) -> T:
        """Run a step on rank 0 and hand its result to every rank.

        Args:
            step: The step, whose result has to be picklable.

        Returns:
            The result of rank 0.

        Raises:
            RuntimeError: If the step failed on rank 0, or did not finish within the timeout.
        """
        if self._group is None:
            return step()
        result, failure = None, None
        if self.rank == 0:
            try:
                result = step()
            except Exception as error:
                failure = error
        outcome = [(result, _describe(failure))]
        dist.broadcast_object_list(outcome, src=0, group=self._group)
        result, message = outcome[0]
        self._raise_failure(failure, [message])
        return result

    @staticmethod
    def _raise_failure(failure: Exception | None, messages: list[str | None]) -> None:
        """Raise the failure of this rank, or name the other ranks that failed."""
        if failure is not None:
            raise failure
        failed = [f"rank {rank}: {text}" for rank, text in enumerate(messages) if text is not None]
        if failed:
            raise RuntimeError("The evaluation failed on " + "; ".join(failed))


def _describe(failure: Exception | None) -> str | None:
    return None if failure is None else f"{type(failure).__name__}: {failure}"
