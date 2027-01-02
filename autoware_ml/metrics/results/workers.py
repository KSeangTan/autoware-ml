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

"""Worker processes that share the matching and counting of an evaluation on one rank."""

from __future__ import annotations

import multiprocessing
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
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

    :meth:`submit` hands out a task during the epoch, :meth:`run` runs many at its end. The results
    come in the order of the tasks, so the number of workers changes no result file. The processes
    start with the first task and stop when the ``with`` block ends.
    """

    # Tasks handed out per worker, which bounds the memory of the tasks and results under way
    TASKS_PER_WORKER: ClassVar[int] = 2
    # Modules the fork server imports once for all workers, those of the tasks among them
    PRELOADED_MODULES: ClassVar[tuple[str, ...]] = (
        "autoware_ml.metrics.eval_mixin",
        "autoware_ml.metrics.segmentation3d.point_cloud",
        "autoware_ml.metrics.tracking3d.suite",
    )

    def __init__(self, num_workers: int) -> None:
        """Start no process yet.

        Args:
            num_workers: Number of worker processes, 0 to run the tasks in this process.
        """
        self._num_workers = num_workers
        self._executor: ProcessPoolExecutor | None = None
        # Submitted tasks whose result nobody took yet, oldest first
        self._pending: deque[tuple[Future, Callable]] = deque()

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
        self._pending.clear()

    def submit(self, task: EvaluationTask[ResultT], collect: Callable[[ResultT], None]) -> None:
        """Hand out a task, and take the results of earlier ones when too many are under way.

        Args:
            task: The task.
            collect: Takes the result, in this process. The results are taken in the order the tasks
                were submitted, the last ones in :meth:`wait`.

        Raises:
            RuntimeError: If a worker process dies.
        """
        if self._num_workers == 0:
            collect(task.run())
            return
        with self._name_dead_worker():
            self._pending.append((self._start().submit(self._run_task, task), collect))
        if len(self._pending) >= self.TASKS_PER_WORKER * self._num_workers:
            self._collect_oldest()

    def wait(self) -> None:
        """Take the results of every submitted task.

        Raises:
            RuntimeError: If a worker process dies.
        """
        while self._pending:
            self._collect_oldest()

    def _collect_oldest(self) -> None:
        future, collect = self._pending.popleft()
        with self._name_dead_worker():
            result = future.result()
        collect(result)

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
        executor = self._start()
        pending: deque[Future[ResultT]] = deque()
        with self._name_dead_worker():
            for task in tasks:
                pending.append(executor.submit(self._run_task, task))
                if len(pending) >= self.TASKS_PER_WORKER * self._num_workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()

    @staticmethod
    @contextmanager
    def _name_dead_worker() -> Iterator[None]:
        """Say what to do when a worker process dies."""
        try:
            yield
        except BrokenProcessPool as error:
            raise RuntimeError(
                "A worker process of the evaluation died, which mostly means that the host ran out "
                "of memory. Lower evaluation.num_eval_workers."
            ) from error

    def _start(self) -> ProcessPoolExecutor:
        """The pool, created with the first task."""
        if self._executor is not None:
            return self._executor
        # A forked copy of this process would inherit its CUDA context and the locks its other
        # threads hold. The fork server starts clean and imports the modules once.
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload(list(self.PRELOADED_MODULES))
        self._executor = ProcessPoolExecutor(
            max_workers=self._num_workers,
            mp_context=context,
            # The workers share the CPU cores already
            initializer=torch.set_num_threads,
            initargs=(1,),
        )
        return self._executor

    @staticmethod
    def _run_task(task: EvaluationTask[ResultT]) -> ResultT:
        return task.run()
