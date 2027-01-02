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

"""Tables of the result files and their columns.

Every rank writes one Parquet file per table, ``<table>_<split>_rank_<n>.parquet``, and the marker
``rank_<n>.json`` once all of them are complete. Every table of frames or boxes repeats the columns
of :data:`FRAME_FIELDS`, so a file can be read without the others. A row of ``tracking_counts``
describes a whole stream instead.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Self

import pyarrow as pa
from pydantic import BaseModel, ConfigDict

from autoware_ml.metrics.detection3d.naming import threshold_token
from autoware_ml.metrics.detection3d.structures import MatchErrors
from autoware_ml.metrics.base import EvalStage, Metric
from autoware_ml.metrics.tracking3d.structures import (
    ClearMotCounts,
    HotaCounts,
    IdentityCounts,
)

# Raised whenever a column is added, removed or changes its meaning. The reader refuses files of
# another version.
FORMAT_VERSION = 3

_NAME = pa.dictionary(pa.int32(), pa.string())

# Identity of a frame, the first columns of every table of frames or boxes. ``frame_id`` is the index of the frame in
# the evaluated split. The other columns are null when the dataset attaches no frame metadata, and
# ``stream_id`` is null as well for a model that does not stream.
FRAME_FIELDS: tuple[pa.Field, ...] = (
    pa.field("frame_id", pa.int64(), nullable=False),
    pa.field("scene", _NAME),
    pa.field("stream_id", pa.int64()),
    pa.field("timestamp", pa.float64()),
)

_BOX_FIELDS: tuple[pa.Field, ...] = (
    pa.field("label", pa.int32(), nullable=False),
    pa.field("class_name", _NAME),
    *(pa.field(name, pa.float32(), nullable=False) for name in ("x", "y", "z")),
    *(pa.field(name, pa.float32(), nullable=False) for name in ("length", "width", "height")),
    pa.field("yaw", pa.float32(), nullable=False),
    # Null for a model or a dataset without velocities
    pa.field("vx", pa.float32()),
    pa.field("vy", pa.float32()),
)


class ResultTable(str, Enum):
    """Tables a rank writes, one file each."""

    FRAMES = "frames"
    DETECTION_MATCHES = "detection_matches"
    TRACKING_COUNTS = "tracking_counts"
    TRACKING_MATCHES = "tracking_matches"
    BBOX_PREDICTIONS = "bbox_predictions"
    BBOX_GT = "bbox_gt"

    def file_name(self, stage: EvalStage, rank: int) -> str:
        """Name of the file one rank writes this table to.

        Args:
            stage: Evaluation stage.
            rank: Rank writing the file.

        Returns:
            The file name.
        """
        return f"{self.value}_{stage.value}_rank_{rank}.parquet"


class BoxKind(str, Enum):
    """What a row of ``detection_matches`` describes."""

    PREDICTION = "pred"
    GROUND_TRUTH = "gt"


class MatchStatus(str, Enum):
    """Outcome of one box at one match threshold, or of a matched pair in the tracking."""

    TRUE_POSITIVE = "TP"
    FALSE_POSITIVE = "FP"
    # A prediction on a ground truth box the suite ignores, neither a true nor a false positive
    IGNORED = "ignored"
    MATCHED = "matched"
    FALSE_NEGATIVE = "FN"


class RankMarker(BaseModel):
    """
    Content of ``rank_<n>.json``, which a rank writes last, so its presence means its files are
    complete.

    Attributes:
      format_version: :data:`FORMAT_VERSION` of the files.
      stage: Evaluation stage.
      rank: Rank that wrote the files.
      world_size: Number of ranks of the evaluation.
      epoch: Training epoch of the evaluated weights, 0 in a test run.
      global_step: Optimizer step of the evaluated weights, 0 in a test run.
      num_rows: Rows of every table the rank wrote, by table name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: int
    stage: EvalStage
    rank: int
    world_size: int
    epoch: int
    global_step: int
    num_rows: dict[ResultTable, int]

    @staticmethod
    def file_name(rank: int) -> str:
        """Name of the marker of one rank.

        Args:
            rank: Rank writing the marker.

        Returns:
            The file name.
        """
        return f"rank_{rank}.json"


@dataclass(frozen=True)
class MatchLayout:
    """Which match columns ``detection_matches`` holds.

    Attributes:
        thresholds: Thresholds of the matching within the classes, ascending.
        error_thresholds: Thresholds the errors of the matches are held at, some of
            ``thresholds``.
        class_agnostic_thresholds: Thresholds of the matching that ignores the classes, ascending.
        ttc: Whether the time-to-collision of every box is held.
    """

    thresholds: tuple[float, ...] = ()
    error_thresholds: tuple[float, ...] = ()
    class_agnostic_thresholds: tuple[float, ...] = ()
    ttc: bool = False

    @classmethod
    def of_metrics(cls, metrics: Iterable[Metric]) -> Self:
        """The columns some metrics read.

        Args:
            metrics: The metrics.

        Returns:
            The layout.
        """
        metrics = tuple(metrics)
        errors = {t for metric in metrics for t in metric.error_thresholds}
        return cls(
            thresholds=tuple(sorted(errors.union(*(m.match_thresholds for m in metrics)))),
            error_thresholds=tuple(sorted(errors)),
            class_agnostic_thresholds=tuple(
                sorted({t for metric in metrics for t in metric.class_agnostic_thresholds})
            ),
            ttc=any(metric.needs_ttc for metric in metrics),
        )


def status_column(threshold: float) -> str:
    """Column of the match status at a threshold, e.g. ``status_0p5m``.

    Args:
        threshold: Match threshold in meters.

    Returns:
        The column name.
    """
    return f"status_{threshold_token(threshold)}"


def matched_id_column(threshold: float) -> str:
    """Column of the id of the box on the other side of a match at a threshold.

    Args:
        threshold: Match threshold in meters.

    Returns:
        The column name.
    """
    return f"matched_id_{threshold_token(threshold)}"


def matched_score_column(threshold: float) -> str:
    """Column of the score of the prediction a ground truth box is matched with at a threshold.

    Args:
        threshold: Match threshold in meters.

    Returns:
        The column name.
    """
    return f"matched_score_{threshold_token(threshold)}"


def error_column(error: str, threshold: float) -> str:
    """Column of one error of the matches at a threshold, e.g. ``translation_error_2m``.

    Args:
        error: Name of the error, a field of :class:`MatchErrors`.
        threshold: Match threshold in meters.

    Returns:
        The column name.
    """
    return f"{error}_{threshold_token(threshold)}"


def class_agnostic_column(column: str) -> str:
    """Column of the matching that ignores the classes, e.g. ``class_agnostic_status_2m``.

    Args:
        column: The column of the matching within the classes.

    Returns:
        The column name.
    """
    return f"class_agnostic_{column}"


def matched_label_column(threshold: float) -> str:
    """Column of the class of the box on the other side of a class-agnostic match.

    Args:
        threshold: Match threshold in meters.

    Returns:
        The column name.
    """
    return class_agnostic_column(f"matched_label_{threshold_token(threshold)}")


def hota_column(count: str) -> str:
    """Column of one HOTA count, a list over the localization thresholds, e.g. ``hota_tp``.

    Args:
        count: Name of the count, a field of :class:`HotaCounts`.

    Returns:
        The column name.
    """
    return f"hota_{count}"


def _count_fields(counts_type: type[BaseModel], nullable: bool) -> tuple[pa.Field, ...]:
    """One column per count, sums of distances and ratios in double precision."""
    return tuple(
        pa.field(name, pa.float64() if field.annotation is float else pa.int64(), nullable=nullable)
        for name, field in counts_type.model_fields.items()
    )


def _tracking_counts_schema() -> pa.Schema:
    return pa.schema(
        (
            pa.field("scene", _NAME, nullable=False),
            pa.field("stream_id", pa.int64(), nullable=False),
            # Scored frames of the stream
            pa.field("num_frames", pa.int32(), nullable=False),
            pa.field("suite", _NAME, nullable=False),
            pa.field("label", pa.int32(), nullable=False),
            pa.field("class_name", _NAME, nullable=False),
            # Score from which a tracked box counts
            pa.field("score_threshold", pa.float64(), nullable=False),
            *_count_fields(ClearMotCounts, nullable=False),
            # Null when no metric of the suite reads them, and at the thresholds of the sweep
            *_count_fields(IdentityCounts, nullable=True),
            # Not fixed-size lists, Parquet cannot read one back that holds nulls
            *(
                pa.field(hota_column(field.name), pa.list_(field.type))
                for field in _count_fields(HotaCounts, nullable=True)
            ),
        )
    )


def _match_fields(threshold: float) -> tuple[pa.Field, ...]:
    return (
        pa.field(status_column(threshold), _NAME),
        pa.field(matched_id_column(threshold), pa.int32()),
        pa.field(matched_score_column(threshold), pa.float32()),
    )


def table_schema(table: ResultTable, match_layout: MatchLayout) -> pa.Schema:
    """Columns of one table.

    Args:
        table: The table.
        match_layout: Match columns of ``detection_matches``.

    Returns:
        The Arrow schema.
    """
    if table is ResultTable.TRACKING_COUNTS:
        return _tracking_counts_schema()
    if table is ResultTable.FRAMES:
        fields = (
            # False for a frame between key frames, which no metric counts
            pa.field("scored", pa.bool_(), nullable=False),
            pa.field("num_predictions", pa.int32(), nullable=False),
            pa.field("num_gt", pa.int32(), nullable=False),
            # Filtered slices that cover the frame, as "<suite>/<slice>"
            pa.field("covered_slices", pa.list_(pa.string()), nullable=False),
            # Suites whose collision provider has a map of the scene
            pa.field("ttc_suites", pa.list_(pa.string()), nullable=False),
            # Row-major 4x4 pose of the frame in the map. Not a fixed-size list, Parquet cannot read
            # one back that holds nulls.
            pa.field("ego_pose", pa.list_(pa.float32())),
            pa.field("map_path", _NAME),
        )
    elif table is ResultTable.DETECTION_MATCHES:
        fields = (
            pa.field("suite", _NAME, nullable=False),
            # Empty for the whole scene and for the unclipped window
            pa.field("slice", _NAME, nullable=False),
            pa.field("window", _NAME, nullable=False),
            pa.field("label", pa.int32(), nullable=False),
            pa.field("class_name", _NAME, nullable=False),
            pa.field("kind", _NAME, nullable=False),
            # Row of the box among the predictions, or the ground truth boxes, of its frame
            pa.field("pred_id", pa.int32()),
            pa.field("gt_id", pa.int32()),
            pa.field("score", pa.float32()),
            # Time-to-collision to ego in seconds, infinite for a box that cannot be reached and
            # NaN for a prediction no metric reads it of
            *((pa.field("ttc", pa.float32()),) if match_layout.ttc else ()),
            *(field for t in match_layout.thresholds for field in _match_fields(t)),
            # In double precision, the metrics average them
            *(
                pa.field(error_column(error, threshold), pa.float64())
                for threshold in match_layout.error_thresholds
                for error in MatchErrors._fields
            ),
            *(
                field
                for threshold in match_layout.class_agnostic_thresholds
                for field in (
                    *(f.with_name(class_agnostic_column(f.name)) for f in _match_fields(threshold)),
                    pa.field(matched_label_column(threshold), pa.int32()),
                )
            ),
        )
    elif table is ResultTable.TRACKING_MATCHES:
        fields = (
            pa.field("suite", _NAME, nullable=False),
            pa.field("label", pa.int32(), nullable=False),
            pa.field("class_name", _NAME, nullable=False),
            pa.field("status", _NAME, nullable=False),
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
    elif table is ResultTable.BBOX_PREDICTIONS:
        fields = (
            pa.field("pred_id", pa.int32(), nullable=False),
            pa.field("score", pa.float32(), nullable=False),
            *_BOX_FIELDS,
        )
    else:
        fields = (
            pa.field("gt_id", pa.int32(), nullable=False),
            *_BOX_FIELDS,
            pa.field("num_points", pa.int32()),
            pa.field("instance_id", pa.int64()),
        )
    return pa.schema((*FRAME_FIELDS, *fields))
