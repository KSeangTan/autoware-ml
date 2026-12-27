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

import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar

Result = TypeVar("Result")


def run_in_own_process(function: Callable[[], Result]) -> Result:
    """Run a function in a new process and return its result once the process has exited.

    Python keeps much of the memory of freed objects for reuse, and every process forked later,
    such as a dataloader worker, inherits it. Only the exit of a process returns all of it. The
    function may start worker processes itself, but must not use CUDA. An error it raises is
    raised here.

    Args:
        function: Function to run. It and its result must be picklable.

    Returns:
        The result of the function.
    """
    # A spawned process would import the main script again, without the logging and the settings
    # the calling process has set up since. A forked one keeps them.
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as executor:
        return executor.submit(function).result()
