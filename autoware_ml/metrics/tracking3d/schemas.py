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

"""Tables of the result files that hold tracking results."""

from __future__ import annotations

from collections.abc import Sequence

import pyarrow as pa
from pydantic import BaseModel

from autoware_ml.metrics.results.schemas import NAME_TYPE, FrameRowTable, ResultTable
from autoware_ml.metrics.tracking3d.structures import (
    ClearMotCounts,
    HotaCounts,
    IdentityCounts,
)


class TrackingCountsTable(ResultTable):
    """Counts of every class of a stream at one score threshold. A row describes a whole stream."""

    name = "tracking_counts"

    @staticmethod
    def hota_column(count: str) -> str:
        """Column of one HOTA count, a list over the localization thresholds, e.g. ``hota_tp``.

        Args:
            count: Name of the count, a field of :class:`HotaCounts`.

        Returns:
            The column name.
        """
        return f"hota_{count}"

    def schema(self) -> pa.Schema:
        """Columns of the stream, then those of the counts."""
        return pa.schema(
            (
                pa.field("scene", NAME_TYPE, nullable=False),
                pa.field("stream_id", pa.int64(), nullable=False),
                # Scored frames of the stream
                pa.field("num_frames", pa.int32(), nullable=False),
                pa.field("suite", NAME_TYPE, nullable=False),
                pa.field("label", pa.int32(), nullable=False),
                pa.field("class_name", NAME_TYPE, nullable=False),
                # Score from which a tracked box counts
                pa.field("score_threshold", pa.float64(), nullable=False),
                *self._count_fields(ClearMotCounts, nullable=False),
                # Null when no metric of the suite reads them, and at the thresholds of the sweep
                *self._count_fields(IdentityCounts, nullable=True),
                # Not fixed-size lists, Parquet cannot read one back that holds nulls
                *(
                    pa.field(self.hota_column(field.name), pa.list_(field.type))
                    for field in self._count_fields(HotaCounts, nullable=True)
                ),
            )
        )

    @staticmethod
    def _count_fields(counts_type: type[BaseModel], nullable: bool) -> Sequence[pa.Field]:
        """One column per count, sums of distances and ratios in double precision."""
        return [
            pa.field(
                name, pa.float64() if field.annotation is float else pa.int64(), nullable=nullable
            )
            for name, field in counts_type.model_fields.items()
        ]


class TrackingMatchesTable(FrameRowTable):
    """CLEAR MOT match of every box at the main score threshold, a matched pair in one row."""

    name = "tracking_matches"

    def _fields(self) -> Sequence[pa.Field]:
        return (
            pa.field("suite", NAME_TYPE, nullable=False),
            pa.field("label", pa.int32(), nullable=False),
            pa.field("class_name", NAME_TYPE, nullable=False),
            pa.field("status", NAME_TYPE, nullable=False),
            # Rows of the boxes in their frame, as in the box tables. Null on the side without one
            pa.field("gt_id", pa.int32()),
            pa.field("pred_id", pa.int32()),
            pa.field("instance_id", pa.int64()),
            pa.field("track_id", pa.int64()),
            pa.field("score", pa.float32()),
            # BEV center distance of a matched pair in meters
            pa.field("distance", pa.float64()),
            pa.field("id_switch", pa.bool_(), nullable=False),
            pa.field("fragmentation", pa.bool_(), nullable=False),
        )
