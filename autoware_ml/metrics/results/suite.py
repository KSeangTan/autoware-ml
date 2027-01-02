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


"""Base of the metric suites that go through the result files."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

from autoware_ml.metrics.base import MetricSuite, StateT
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.schemas import ResultTable
from autoware_ml.metrics.results.writer import ResultWriter


class StoredResultSuite(MetricSuite[StateT]):
    """A suite whose ranks write what the metrics read, instead of gathering their state.

    Every rank calls :meth:`compute_local` for its own frames, and rank 0 computes the metrics in
    :meth:`finalize` from the files of all ranks.
    """

    @property
    def stores_results(self) -> bool:
        """Whether every metric of the stage reads only what the result files hold."""
        components = self.active_components()
        return bool(components) and all(c.reads_stored_results for c in components)

    @abstractmethod
    def result_tables(self, writes_boxes: bool) -> Sequence[ResultTable]:
        """Tables the suite writes.

        Args:
            writes_boxes: Whether the evaluation writes the tables for analysis as well, which no
                metric reads.

        Returns:
            The tables.
        """

    @abstractmethod
    def compute_local(self, writer: ResultWriter, frames: FrameLog) -> None:
        """Write what the metrics read of the frames of this rank.

        Args:
            writer: Writer of the result files of this rank.
            frames: Frames this rank evaluated.
        """

    @abstractmethod
    def finalize(self, reader: ResultReader) -> MetricReport:
        """Compute the metrics from the files of every rank.

        Args:
            reader: Reader of the result files.

        Returns:
            The suite's report.
        """
