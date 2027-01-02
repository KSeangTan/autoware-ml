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

"""Tracking results read from the result files of every rank."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping

from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.tracking3d.results import CountsT, TrackingResults
from autoware_ml.metrics.tracking3d.schemas import TrackingCountsTable
from autoware_ml.metrics.tracking3d.structures import (
    HOTA_LOCALIZATION_THRESHOLDS,
    ClearMotCounts,
    HotaCounts,
    HotaCurve,
    IdentityCounts,
)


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
        return ClearMotCounts.model_validate(
            {name: row[name] for name in ClearMotCounts.model_fields}
        )

    @staticmethod
    def _identity_row(row: Mapping[str, object]) -> IdentityCounts:
        return IdentityCounts.model_validate(
            {name: row[name] for name in IdentityCounts.model_fields}
        )

    @staticmethod
    def _hota_row(row: Mapping[str, object]) -> HotaCurve:
        columns = {
            name: row[TrackingCountsTable.hota_column(name)] for name in HotaCounts.model_fields
        }
        return HotaCurve(
            counts=tuple(
                HotaCounts.model_validate({name: values[index] for name, values in columns.items()})
                for index in range(len(HOTA_LOCALIZATION_THRESHOLDS))
            )
        )
