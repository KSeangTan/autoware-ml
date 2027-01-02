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

"""Tests of the worker processes of an evaluation."""

from __future__ import annotations

import importlib.util
import os
import unittest
from collections.abc import Iterator
from dataclasses import dataclass

from autoware_ml.metrics.results.workers import EvaluationTask, EvaluationWorkers


@dataclass(frozen=True)
class _Square(EvaluationTask[tuple[int, int]]):
    """Squares a number and names the process that did."""

    value: int

    def run(self) -> tuple[int, int]:
        """The square and the process."""
        return self.value**2, os.getpid()


@dataclass(frozen=True)
class _Fail(EvaluationTask[None]):
    """Raises an error."""

    def run(self) -> None:
        """Fail."""
        raise ValueError("the boxes carry no labels")


@dataclass(frozen=True)
class _Die(EvaluationTask[None]):
    """Ends its process, as the kernel does when the host is out of memory."""

    def run(self) -> None:
        """Exit without a result."""
        os._exit(1)


class TestEvaluationWorkers(unittest.TestCase):
    """Order, memory and failures of the tasks."""

    def test_results_come_in_the_order_of_the_tasks(self) -> None:
        """
        Input: 20 tasks without workers and with two.
        Expected: the same results in the same order, from this process without workers and from
            other processes with them.
        """
        for num_workers in (0, 2):
            with self.subTest(num_workers=num_workers), EvaluationWorkers(num_workers) as workers:
                results = list(workers.run(_Square(value) for value in range(20)))
                self.assertEqual([square for square, _ in results], [v**2 for v in range(20)])
                in_this_process = {process == os.getpid() for _, process in results}
                self.assertEqual(in_this_process, {num_workers == 0})

    def test_tasks_are_taken_as_the_workers_get_free(self) -> None:
        """
        Input: 20 tasks from a generator for two workers.
        Expected: no more tasks are under way than two per worker.
        """
        taken = 0

        def tasks() -> Iterator[_Square]:
            nonlocal taken
            for value in range(20):
                taken += 1
                yield _Square(value)

        with EvaluationWorkers(2) as workers:
            for num_results, _ in enumerate(workers.run(tasks()), start=1):
                self.assertLess(taken - num_results, 4)
        self.assertEqual(taken, 20)

    def test_submitted_tasks_are_collected_in_order(self) -> None:
        """
        Input: 20 tasks submitted one by one, without workers and with two.
        Expected: the results come in the order of the tasks, no more than four tasks are under way,
            and none is after the wait.
        """
        for num_workers in (0, 2):
            with self.subTest(num_workers=num_workers), EvaluationWorkers(num_workers) as workers:
                squares: list[int] = []
                for value in range(20):
                    workers.submit(_Square(value), lambda result: squares.append(result[0]))
                    self.assertLess(value + 1 - len(squares), 4)
                workers.wait()
                self.assertEqual(squares, [value**2 for value in range(20)])

    def test_the_error_of_a_submitted_task_is_raised(self) -> None:
        """
        Input: a submitted task that fails, and one whose process dies.
        Expected: the wait raises the error, and names the setting for the dead process.
        """
        cases = (
            (_Fail(), ValueError, "carry no labels"),
            (_Die(), RuntimeError, "num_eval_workers"),
        )
        for task, error, message in cases:
            with self.subTest(task=task), EvaluationWorkers(2) as workers:
                workers.submit(task, self.fail)
                with self.assertRaisesRegex(error, message):
                    workers.wait()

    def test_the_error_of_a_task_is_raised(self) -> None:
        """
        Input: a task that fails between others.
        Expected: its error, without workers and with two.
        """
        for num_workers in (0, 2):
            with self.subTest(num_workers=num_workers), EvaluationWorkers(num_workers) as workers:
                with self.assertRaisesRegex(ValueError, "carry no labels"):
                    list(workers.run([_Square(1), _Fail(), _Square(2)]))

    def test_a_dead_worker_names_the_setting(self) -> None:
        """
        Input: a task whose process dies.
        Expected: RuntimeError naming the setting to lower.
        """
        with EvaluationWorkers(2) as workers:
            with self.assertRaisesRegex(RuntimeError, "evaluation.num_eval_workers"):
                list(workers.run([_Square(1), _Die(), _Square(2)]))

    def test_the_preloaded_modules_exist(self) -> None:
        """
        Input: the modules the fork server imports, which ignores a missing one.
        Expected: every one is found.
        """
        for module in EvaluationWorkers.PRELOADED_MODULES:
            self.assertIsNotNone(importlib.util.find_spec(module), module)


if __name__ == "__main__":
    unittest.main()
