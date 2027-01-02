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

"""Tables of the result files that hold detections."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Self

import pyarrow as pa

from autoware_ml.metrics.base import Metric
from autoware_ml.metrics.detection3d.naming import threshold_token
from autoware_ml.metrics.detection3d.structures import MatchErrors
from autoware_ml.metrics.results.schemas import NAME_TYPE, FrameRowTable


class BoxKind(str, Enum):
    """What a row of ``detection_matches`` describes."""

    PREDICTION = "pred"
    GROUND_TRUTH = "gt"


@dataclass(frozen=True)
class DetectionMatchesTable(FrameRowTable):
    """Outcome of every box at the match thresholds the metrics read.

    Attributes:
        thresholds: Thresholds of the matching within the classes, ascending.
        error_thresholds: Thresholds the errors of the matches are held at, some of
            ``thresholds``.
        class_agnostic_thresholds: Thresholds of the matching that ignores the classes, ascending.
        ttc: Whether the time-to-collision of every box is held.
    """

    name = "detection_matches"

    thresholds: tuple[float, ...] = ()
    error_thresholds: tuple[float, ...] = ()
    class_agnostic_thresholds: tuple[float, ...] = ()
    ttc: bool = False

    @classmethod
    def of_metrics(cls, metrics: Iterable[Metric]) -> Self:
        """The table with the columns some metrics read.

        Args:
            metrics: The metrics.

        Returns:
            The table.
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

    def merge(self, other: Self) -> Self:
        """The table that holds the match columns of both.

        Args:
            other: The table of another suite.

        Returns:
            The table.
        """
        return type(self)(
            thresholds=tuple(sorted({*self.thresholds, *other.thresholds})),
            error_thresholds=tuple(sorted({*self.error_thresholds, *other.error_thresholds})),
            class_agnostic_thresholds=tuple(
                sorted({*self.class_agnostic_thresholds, *other.class_agnostic_thresholds})
            ),
            ttc=self.ttc or other.ttc,
        )

    @staticmethod
    def status_column(threshold: float) -> str:
        """Column of the match status at a threshold, e.g. ``status_0p5m``.

        Args:
            threshold: Match threshold in meters.

        Returns:
            The column name.
        """
        return f"status_{threshold_token(threshold)}"

    @staticmethod
    def matched_id_column(threshold: float) -> str:
        """Column of the id of the box on the other side of a match at a threshold.

        Args:
            threshold: Match threshold in meters.

        Returns:
            The column name.
        """
        return f"matched_id_{threshold_token(threshold)}"

    @staticmethod
    def matched_score_column(threshold: float) -> str:
        """Column of the score of the prediction a ground truth box is matched with.

        Args:
            threshold: Match threshold in meters.

        Returns:
            The column name.
        """
        return f"matched_score_{threshold_token(threshold)}"

    @staticmethod
    def error_column(error: str, threshold: float) -> str:
        """Column of one error of the matches at a threshold, e.g. ``translation_error_2m``.

        Args:
            error: Name of the error, a field of :class:`MatchErrors`.
            threshold: Match threshold in meters.

        Returns:
            The column name.
        """
        return f"{error}_{threshold_token(threshold)}"

    @staticmethod
    def class_agnostic_column(column: str) -> str:
        """Column of the matching that ignores the classes, e.g. ``class_agnostic_status_2m``.

        Args:
            column: The column of the matching within the classes.

        Returns:
            The column name.
        """
        return f"class_agnostic_{column}"

    @classmethod
    def matched_label_column(cls, threshold: float) -> str:
        """Column of the class of the box on the other side of a class-agnostic match.

        Args:
            threshold: Match threshold in meters.

        Returns:
            The column name.
        """
        return cls.class_agnostic_column(f"matched_label_{threshold_token(threshold)}")

    def _fields(self) -> Sequence[pa.Field]:
        return (
            pa.field("suite", NAME_TYPE, nullable=False),
            # Empty for the whole scene and for the unclipped window
            pa.field("slice", NAME_TYPE, nullable=False),
            pa.field("window", NAME_TYPE, nullable=False),
            pa.field("label", pa.int32(), nullable=False),
            pa.field("class_name", NAME_TYPE, nullable=False),
            pa.field("kind", NAME_TYPE, nullable=False),
            # Row of the box among the predictions, or the ground truth boxes, of its frame
            pa.field("pred_id", pa.int32()),
            pa.field("gt_id", pa.int32()),
            pa.field("score", pa.float32()),
            # Time-to-collision to ego in seconds, infinite for a box that cannot be reached and
            # NaN for a prediction no metric reads it of
            *((pa.field("ttc", pa.float32()),) if self.ttc else ()),
            *(field for t in self.thresholds for field in self._match_fields(t)),
            # In double precision, the metrics average them
            *(
                pa.field(self.error_column(error, threshold), pa.float64())
                for threshold in self.error_thresholds
                for error in MatchErrors._fields
            ),
            *(
                field
                for threshold in self.class_agnostic_thresholds
                for field in self._class_agnostic_fields(threshold)
            ),
        )

    def _match_fields(self, threshold: float) -> Sequence[pa.Field]:
        return (
            pa.field(self.status_column(threshold), NAME_TYPE),
            pa.field(self.matched_id_column(threshold), pa.int32()),
            pa.field(self.matched_score_column(threshold), pa.float32()),
        )

    def _class_agnostic_fields(self, threshold: float) -> Sequence[pa.Field]:
        return (
            *(
                field.with_name(self.class_agnostic_column(field.name))
                for field in self._match_fields(threshold)
            ),
            pa.field(self.matched_label_column(threshold), pa.int32()),
        )


class _BoxTable(FrameRowTable):
    """A table of boxes before any filter of a suite."""

    @staticmethod
    def _box_fields() -> Sequence[pa.Field]:
        """Columns of a box, whichever side it is of."""
        return (
            pa.field("label", pa.int32(), nullable=False),
            pa.field("class_name", NAME_TYPE),
            *(
                pa.field(name, pa.float32(), nullable=False)
                for name in ("x", "y", "z", "length", "width", "height", "yaw")
            ),
            # Null for a model or a dataset without velocities
            pa.field("vx", pa.float32()),
            pa.field("vy", pa.float32()),
        )


class BoxPredictionsTable(_BoxTable):
    """Every predicted box."""

    name = "bbox_predictions"

    def _fields(self) -> Sequence[pa.Field]:
        return (
            pa.field("pred_id", pa.int32(), nullable=False),
            pa.field("score", pa.float32(), nullable=False),
            *self._box_fields(),
        )


class BoxGroundTruthTable(_BoxTable):
    """Every ground truth box."""

    name = "bbox_gt"

    def _fields(self) -> Sequence[pa.Field]:
        return (
            pa.field("gt_id", pa.int32(), nullable=False),
            *self._box_fields(),
            pa.field("num_points", pa.int32()),
            pa.field("instance_id", pa.int64()),
        )
