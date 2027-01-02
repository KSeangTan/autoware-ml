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


"""What the tracking metrics read, from the frames in memory or from the result files."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from typing import ClassVar, TypeVar

from pydantic import BaseModel, ConfigDict

from autoware_ml.metrics.base import Metric
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.tracking3d.schemas import TrackingCountsTable
from autoware_ml.metrics.tracking3d.stream_counts import TrackingStreamMatch
from autoware_ml.metrics.tracking3d.structures import (
    ClearMotCounts,
    HotaCounts,
    HotaCurve,
    IdentityCounts,
    TrackingFrame,
)

CountsT = TypeVar("CountsT", ClearMotCounts, IdentityCounts, HotaCurve)


class TrackingResults(ABC):
    """Counts of every class over all streams, which the tracking metrics turn into values.

    :class:`TrackingState` counts the frames in memory, :class:`StoredTrackingResults` adds up
    the counts in the result files of every rank.

    Attributes:
        class_names: Class names in label order.
        score_threshold: Score from which a tracked box counts.
        sweep_score_thresholds: Further score thresholds searched for the best MOTA.
    """

    class_names: tuple[str, ...]
    score_threshold: float
    sweep_score_thresholds: tuple[float, ...]

    @abstractmethod
    def clear_mot_counts(self, score_threshold: float) -> Mapping[int, ClearMotCounts]:
        """CLEAR MOT counts of every class.

        Args:
            score_threshold: Score from which a tracked box counts, ``score_threshold`` or one of
                ``sweep_score_thresholds``.

        Returns:
            The counts by class, in class order.
        """

    @abstractmethod
    def identity_counts(self) -> Mapping[int, IdentityCounts]:
        """Identity counts of every class at ``score_threshold``, in class order."""

    @abstractmethod
    def hota_curves(self) -> Mapping[int, HotaCurve]:
        """HOTA counts of every class at ``score_threshold``, in class order."""

    @staticmethod
    def _total_by_class(
        counts_type: type[CountsT], counts: Mapping[int, Sequence[CountsT]]
    ) -> Mapping[int, CountsT]:
        """Add up the counts the streams have of every class.

        Args:
            counts_type: Type of the counts.
            counts: Counts of every stream by class.

        Returns:
            The sums by class, in class order.
        """
        return {label: counts_type.total(counts[label]) for label in sorted(counts)}


class TrackingMetric(Metric[TrackingResults]):
    """A tracking metric that reads only the counts of :class:`TrackingResults`.

    The ranks write no more counts than the metrics of a suite name here. The CLEAR MOT counts at
    the score threshold are always written.

    Attributes:
        needs_score_sweep: Whether the metric reads the CLEAR MOT counts at
            ``sweep_score_thresholds``.
        needs_identity_counts: Whether the metric reads the identity counts.
        needs_hota_curves: Whether the metric reads the HOTA counts.
    """

    reads_stored_results = True
    needs_score_sweep: ClassVar[bool] = False
    needs_identity_counts: ClassVar[bool] = False
    needs_hota_curves: ClassVar[bool] = False


class TrackingState(BaseModel, TrackingResults):
    """Frames of every stream, each stream in time order."""

    model_config = ConfigDict(frozen=True, strict=True)

    streams: list[list[TrackingFrame]]
    class_names: tuple[str, ...]
    match_distance: float
    score_threshold: float
    sweep_score_thresholds: tuple[float, ...]

    @cached_property
    def _matches(self) -> Sequence[TrackingStreamMatch]:
        """Match of every stream at ``score_threshold``, shared by the metrics."""
        return self._match(self.score_threshold)

    def _match(self, score_threshold: float) -> Sequence[TrackingStreamMatch]:
        return [
            TrackingStreamMatch(stream, self.match_distance, score_threshold)
            for stream in self.streams
        ]

    def clear_mot_counts(self, score_threshold: float) -> Mapping[int, ClearMotCounts]:
        """CLEAR MOT counts of every class, see :meth:`TrackingResults.clear_mot_counts`."""
        matches = (
            self._matches
            if score_threshold == self.score_threshold
            else self._match(score_threshold)
        )
        return self._count(ClearMotCounts, matches, TrackingStreamMatch.clear_mot_counts)

    def identity_counts(self) -> Mapping[int, IdentityCounts]:
        """Identity counts of every class at ``score_threshold``, in class order."""
        return self._count(IdentityCounts, self._matches, TrackingStreamMatch.identity_counts)

    def hota_curves(self) -> Mapping[int, HotaCurve]:
        """HOTA counts of every class at ``score_threshold``, in class order."""
        return self._count(HotaCurve, self._matches, TrackingStreamMatch.hota_curve)

    def _count(
        self,
        counts_type: type[CountsT],
        matches: Sequence[TrackingStreamMatch],
        count: Callable[[TrackingStreamMatch, int], CountsT],
    ) -> Mapping[int, CountsT]:
        """Count every class of every stream and add up the streams."""
        counts: dict[int, list[CountsT]] = defaultdict(list)
        for match in matches:
            for label in match.classes:
                counts[label].append(count(match, label))
        return self._total_by_class(counts_type, counts)


class StoredTrackingResults(TrackingResults):
    """The counts of one suite, added up over the streams of every rank."""

    def __init__(
        self,
        reader: ResultReader,
        suite: str,
        class_names: tuple[str, ...],
        score_threshold: float,
        sweep_score_thresholds: tuple[float, ...],
    ) -> None:
        """Read the counts of the suite.

        Args:
            reader: Reader of the result files.
            suite: Log prefix of the suite.
            class_names: Class names in label order.
            score_threshold: Score from which a tracked box counts.
            sweep_score_thresholds: Further score thresholds searched for the best MOTA.
        """
        self.class_names = class_names
        self.score_threshold = score_threshold
        self.sweep_score_thresholds = sweep_score_thresholds
        # Rows of the streams by score threshold
        self._rows: dict[float, list[Mapping[str, object]]] = defaultdict(list)
        for row in reader.read_tracking_counts(suite).to_pylist():
            self._rows[row["score_threshold"]].append(row)

    def clear_mot_counts(self, score_threshold: float) -> Mapping[int, ClearMotCounts]:
        """CLEAR MOT counts of every class, see :meth:`TrackingResults.clear_mot_counts`."""
        return self._count(ClearMotCounts, score_threshold, self._clear_mot_row)

    def identity_counts(self) -> Mapping[int, IdentityCounts]:
        """Identity counts of every class at ``score_threshold``, in class order."""
        return self._count(IdentityCounts, self.score_threshold, self._identity_row)

    def hota_curves(self) -> Mapping[int, HotaCurve]:
        """HOTA counts of every class at ``score_threshold``, in class order."""
        return self._count(HotaCurve, self.score_threshold, self._hota_row)

    def _count(
        self,
        counts_type: type[CountsT],
        score_threshold: float,
        parse: Callable[[Mapping[str, object]], CountsT],
    ) -> Mapping[int, CountsT]:
        """Parse the rows at a score threshold and add up the streams."""
        counts: dict[int, list[CountsT]] = defaultdict(list)
        for row in self._rows.get(score_threshold, ()):
            counts[row["label"]].append(parse(row))
        return self._total_by_class(counts_type, counts)

    @staticmethod
    def _clear_mot_row(row: Mapping[str, object]) -> ClearMotCounts:
        return ClearMotCounts(**{name: row[name] for name in ClearMotCounts.model_fields})

    @staticmethod
    def _identity_row(row: Mapping[str, object]) -> IdentityCounts:
        return IdentityCounts(**{name: row[name] for name in IdentityCounts.model_fields})

    @staticmethod
    def _hota_row(row: Mapping[str, object]) -> HotaCurve:
        columns = [row[TrackingCountsTable.hota_column(name)] for name in HotaCounts.model_fields]
        return HotaCurve(
            counts=tuple(
                HotaCounts(**dict(zip(HotaCounts.model_fields, values, strict=True)))
                for values in zip(*columns, strict=True)
            )
        )
