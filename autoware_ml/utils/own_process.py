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

"""Running memory heavy work in a process of its own."""

import logging
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from logging.handlers import QueueHandler, QueueListener
from queue import Queue
from typing import TypeVar

Result = TypeVar("Result")


class _RecordForwarder(logging.Handler):
    """Hands a log record of another process to the logger of the same name in this one."""

    def emit(self, record: logging.LogRecord) -> None:
        """Log the record as if this process had raised it.

        Args:
            record: Record received from the other process.
        """
        logging.getLogger(record.name).handle(record)


def _set_up_process(start_method: str, queue: Queue, level: int) -> None:
    """Start workers like the calling process does and send every log record to a queue.

    Args:
        start_method: Start method of the worker processes in the starting process.
        queue: Queue the starting process reads the records from.
        level: Level of the root logger in the starting process.
    """
    # A spawned process spawns its workers by default, and those would start without the handler
    multiprocessing.set_start_method(start_method, force=True)
    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(QueueHandler(queue))


def run_in_own_process(function: Callable[[], Result]) -> Result:
    """Run a function in a new process and return its result once the process has exited.

    Python keeps much of the memory of freed objects for reuse, and every process forked later,
    such as a dataloader worker, inherits it. Only the exit of a process returns all of it. The
    function may start worker processes itself. An error it raises is raised here, and its log
    records go through the loggers of the calling process.

    Args:
        function: Function to run. It and its result must be picklable.

    Returns:
        The result of the function.
    """
    # A forked process would inherit the threads and the CUDA state of a training process
    context = multiprocessing.get_context("spawn")
    # The queue of a manager sends every record at once. A multiprocessing queue sends from a
    # thread, which the workers the function forks do not have, so their records would be lost.
    with context.Manager() as manager:
        queue = manager.Queue()
        listener = QueueListener(queue, _RecordForwarder())
        listener.start()
        try:
            with ProcessPoolExecutor(
                max_workers=1,
                mp_context=context,
                initializer=_set_up_process,
                initargs=(
                    multiprocessing.get_start_method(),
                    queue,
                    logging.getLogger().level,
                ),
            ) as executor:
                return executor.submit(function).result()
        finally:
            listener.stop()
