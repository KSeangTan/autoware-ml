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
        matches = {t for metric in metrics for t in metric.match_thresholds}
        errors = {t for metric in metrics for t in metric.error_thresholds}
        return cls(
            thresholds=tuple(sorted(matches | errors)),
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
            thresholds=tuple(sorted(set(self.thresholds) | set(other.thresholds))),
            error_thresholds=tuple(
                sorted(set(self.error_thresholds) | set(other.error_thresholds))
            ),
            class_agnostic_thresholds=tuple(
                sorted(set(self.class_agnostic_thresholds) | set(other.class_agnostic_thresholds))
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
        fields = [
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
        ]
        if self.ttc:
            # Time-to-collision to ego in seconds, infinite for a box that cannot be reached and
            # NaN for a prediction no metric reads it of
            fields.append(pa.field("ttc", pa.float32()))
        for threshold in self.thresholds:
            fields += self._match_fields(threshold)
        # In double precision, the metrics average them
        fields += [
            pa.field(self.error_column(error, threshold), pa.float64())
            for threshold in self.error_thresholds
            for error in MatchErrors._fields
        ]
        for threshold in self.class_agnostic_thresholds:
            fields += self._class_agnostic_fields(threshold)
        return fields

    def _match_fields(self, threshold: float) -> Sequence[pa.Field]:
        return (
            pa.field(self.status_column(threshold), NAME_TYPE),
            pa.field(self.matched_id_column(threshold), pa.int32()),
            pa.field(self.matched_score_column(threshold), pa.float32()),
        )

    def _class_agnostic_fields(self, threshold: float) -> Sequence[pa.Field]:
        fields = [
            field.with_name(self.class_agnostic_column(field.name))
            for field in self._match_fields(threshold)
        ]
        fields.append(pa.field(self.matched_label_column(threshold), pa.int32()))
        return fields


class _BoxTable(FrameRowTable):
    """A table of boxes before any filter of a suite."""

    @staticmethod
    def _box_fields() -> list[pa.Field]:
        """Columns of a box, whichever side it is of."""
        fields = [
            pa.field("label", pa.int32(), nullable=False),
            pa.field("class_name", NAME_TYPE),
        ]
        fields += [
            pa.field(name, pa.float32(), nullable=False)
            for name in ("x", "y", "z", "length", "width", "height", "yaw")
        ]
        # Null for a model or a dataset without velocities
        fields += [pa.field(name, pa.float32()) for name in ("vx", "vy")]
        return fields


class BoxPredictionsTable(_BoxTable):
    """Every predicted box."""

    name = "bbox_predictions"

    def _fields(self) -> Sequence[pa.Field]:
        return [
            pa.field("pred_id", pa.int32(), nullable=False),
            pa.field("score", pa.float32(), nullable=False),
        ] + self._box_fields()


class BoxGroundTruthTable(_BoxTable):
    """Every ground truth box."""

    name = "bbox_gt"

    def _fields(self) -> Sequence[pa.Field]:
        fields = [pa.field("gt_id", pa.int32(), nullable=False)]
        fields += self._box_fields()
        fields += [pa.field("num_points", pa.int32()), pa.field("instance_id", pa.int64())]
        return fields
