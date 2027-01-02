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


"""Base of the metric suites of an evaluation, which goes through the result files."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import Any

from autoware_ml.metrics.base import IDENTITY, Metric, MetricFilter, MetricSuite, StateT
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.schemas import ResultTable
from autoware_ml.metrics.results.workers import EvaluationWorkers
from autoware_ml.metrics.results.writer import ResultWriter


class StoredResultSuite(MetricSuite[StateT]):
    """A suite whose ranks write what the metrics read.

    Every rank calls :meth:`compute_local` for its own frames, and rank 0 computes the metrics in
    :meth:`finalize` from the files of all ranks.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Start without a covered frame.

        Args:
            *args: Forwarded to :class:`MetricSuite`.
            **kwargs: Forwarded to :class:`MetricSuite`.
        """
        super().__init__(*args, **kwargs)
        # Frames of this rank that every filter covers, by the cache key of the filter. They only
        # go to the result files.
        self._covered_frames: dict[str, list[int]] = {}

    def reset(self) -> None:
        """Clear the accumulated frames."""
        super().reset()
        self._covered_frames = {}

    def use_workers(self, workers: EvaluationWorkers) -> None:
        """Take the workers of an evaluation before its first batch.

        A suite that computes its results during the epoch overrides it to submit tasks in
        :meth:`update`. Their results are in when :meth:`compute_local` runs.

        Args:
            workers: The workers, which also come to :meth:`compute_local`.
        """

    def _reported_components(self) -> list[Metric[StateT]]:
        """Components of every view of the suite that report at its stage."""
        return [c for c in self._filterable_components() if self._stage in c.stages]

    def _register_component_filters(self) -> None:
        """Collect the distinct filters, see :meth:`MetricSuite._register_component_filters`.

        Raises:
            ValueError: If two different filters share a name, by which the result files tell the
                slices apart.
        """
        super()._register_component_filters()
        names = [metric_filter.name for metric_filter in self._component_filters]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"{type(self).__name__} has different filters named {duplicates}, give each a "
                "name of its own."
            )

    def _slice_name(self, metric_filter: MetricFilter) -> str:
        """Name of the slice of a filter in the result files, empty for the whole scene.

        Equal filters share a slice, whatever name they report under.

        Args:
            metric_filter: The filter.

        Returns:
            The name.
        """
        index = self._filter_index(metric_filter)
        return IDENTITY.name if index is None else self._component_filters[index].name

    def _cover_frame(self, metric_filter: MetricFilter, frame_id: int | None) -> None:
        """Note that a filter covers a frame.

        Args:
            metric_filter: The filter.
            frame_id: Index of the frame in its split, ``None`` when no dataset serves it.
        """
        if frame_id is not None:
            self._covered_frames.setdefault(metric_filter.cache_key, []).append(frame_id)

    def _write_coverage(self, frames: FrameLog) -> None:
        """Note the frames of this rank that every filtered slice covers.

        Args:
            frames: Frames this rank evaluated.
        """
        for metric_filter, _ in self._filter_groups(self._reported_components()):
            key = self._stored_slice_key(metric_filter)
            if key is not None:
                frames.cover(key, self._covered_frames.get(metric_filter.cache_key, []))

    def _stored_slice_key(self, metric_filter: MetricFilter) -> str | None:
        """Name of the slice of a filter in the ``frames`` table, ``None`` for the whole scene.

        Args:
            metric_filter: The filter.

        Returns:
            The name.
        """
        name = self._slice_name(metric_filter)
        return self.covered_slice_key(name) if name else None

    def _num_stored_frames(self, reader: ResultReader, metric_filter: MetricFilter) -> int:
        """Frames the slice of a filter holds over every rank.

        Args:
            reader: Reader of the result files.
            metric_filter: The filter.

        Returns:
            The number of frames.
        """
        return reader.num_scored_frames(self._stored_slice_key(metric_filter))

    def _log_stored_coverage(self, reader: ResultReader) -> None:
        """Log how many frames every filter covers.

        Args:
            reader: Reader of the result files.
        """
        for metric_filter, _ in self._filter_groups(self._reported_components()):
            if metric_filter.name:
                self._log_filter_coverage(
                    metric_filter,
                    self._num_stored_frames(reader, metric_filter),
                    reader.num_scored_frames(),
                )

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
    def compute_local(
        self, writer: ResultWriter, frames: FrameLog, workers: EvaluationWorkers
    ) -> None:
        """Write what the metrics read of the frames of this rank.

        Args:
            writer: Writer of the result files of this rank.
            frames: Frames this rank evaluated.
            workers: Processes that take a part of the work.
        """

    @abstractmethod
    def finalize(self, reader: ResultReader) -> MetricReport:
        """Compute the metrics from the files of every rank.

        Args:
            reader: Reader of the result files.

        Returns:
            The suite's report.
        """
