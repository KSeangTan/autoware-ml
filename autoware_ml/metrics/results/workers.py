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

"""Worker processes that share the matching at the end of an evaluation on one rank."""

from __future__ import annotations

import multiprocessing
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from types import TracebackType
from typing import ClassVar, Generic, Self, TypeVar

import torch

ResultT = TypeVar("ResultT")


class EvaluationTask(ABC, Generic[ResultT]):
    """A part of the evaluation that needs nothing but what it holds.

    A task and its result travel between processes, so both have to be picklable. Hold NumPy arrays
    instead of tensors, which PyTorch may share by an open file each.
    """

    @abstractmethod
    def run(self) -> ResultT:
        """Compute the result.

        Returns:
            The result.
        """


class EvaluationWorkers:
    """Runs tasks in worker processes, or in this process without workers.

    The results come in the order of the tasks, so the number of workers changes no result file.
    The processes live as long as the ``with`` block, and start with its first task.
    """

    # Tasks handed out per worker, which bounds the memory of the tasks and results under way
    TASKS_PER_WORKER: ClassVar[int] = 2
    # Modules the fork server imports once for all workers, those of the tasks among them
    PRELOADED_MODULES: ClassVar[tuple[str, ...]] = (
        "autoware_ml.metrics.eval_mixin",
        "autoware_ml.metrics.tracking3d.suite",
    )

    def __init__(self, num_workers: int) -> None:
        """Start no process yet.

        Args:
            num_workers: Number of worker processes, 0 to run the tasks in this process.
        """
        self._num_workers = num_workers
        self._executor: ProcessPoolExecutor | None = None

    def __enter__(self) -> Self:
        """Return the workers."""
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stop the processes, without the tasks that have not started."""
        if self._executor is not None:
            self._executor.shutdown(cancel_futures=True)
            self._executor = None

    def run(self, tasks: Iterable[EvaluationTask[ResultT]]) -> Iterator[ResultT]:
        """Run tasks and give their results in the same order.

        Args:
            tasks: The tasks. They are taken one after the other as the workers get free, so a
                generator never holds all of them in memory.

        Yields:
            The result of every task.

        Raises:
            RuntimeError: If a worker process dies.
        """
        if self._num_workers == 0:
            for task in tasks:
                yield task.run()
            return
        if self._executor is None:
            self._executor = self._start()
        pending: deque[Future[ResultT]] = deque()
        try:
            for task in tasks:
                pending.append(self._executor.submit(self._run_task, task))
                if len(pending) >= self.TASKS_PER_WORKER * self._num_workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        except BrokenProcessPool as error:
            raise RuntimeError(
                "A worker process of the evaluation died, which mostly means that the host ran out "
                "of memory. Lower evaluation.num_eval_workers."
            ) from error

    def _start(self) -> ProcessPoolExecutor:
        # A forked copy of this process would inherit its CUDA context and the locks its other
        # threads hold. The fork server starts clean and imports the modules once.
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload(list(self.PRELOADED_MODULES))
        return ProcessPoolExecutor(
            max_workers=self._num_workers,
            mp_context=context,
            # The workers share the CPU cores already
            initializer=torch.set_num_threads,
            initargs=(1,),
        )

    @staticmethod
    def _run_task(task: EvaluationTask[ResultT]) -> ResultT:
        return task.run()
