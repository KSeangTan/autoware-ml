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

"""The frames one rank evaluates, for the ``frames`` table and the frame columns of the others."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Int64

from autoware_ml.metrics.detection3d.observation import StreamIds
from autoware_ml.metrics.eval_output import Detection3DEvalFrame, Segmentation3DEvalFrame
from autoware_ml.metrics.results.schemas import FrameRowTable, FramesTable
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.models.detection3d.task_modules.streaming import StreamContinuity


class FrameRecord(NamedTuple):
    """One evaluated frame.

    Attributes:
        frame_id: Index of the frame in the evaluated split.
        scene: Scene identifier, ``None`` without frame metadata.
        stream_id: Stream the frame belongs to, ``None`` for a model that does not stream.
        timestamp: Sample time in seconds, ``None`` without frame metadata.
        scored: Whether the metrics count the frame.
        num_predictions: Predicted boxes, ``None`` for a model that predicts none.
        num_gt: Ground truth boxes, before any filter of a suite, ``None`` like the predictions.
        num_points: Evaluated points, ``None`` for a model that segments none.
        ego_pose: Row-major 4x4 pose in the map, ``None`` without frame metadata.
        map_path: Lanelet map of the scene, ``None`` for a scene without one.
    """

    frame_id: int
    scene: str | None
    stream_id: int | None
    timestamp: float | None
    scored: bool
    num_predictions: int | None
    num_gt: int | None
    num_points: int | None
    ego_pose: Sequence[float] | None
    map_path: str | None


class FrameColumns:
    """The frame columns every table starts with, for rows that name their frame by position."""

    def __init__(self, records: Sequence[FrameRecord]) -> None:
        """Convert the records once.

        Args:
            records: The frames the rows point to.
        """
        self._columns = {
            field.name: _to_arrow([getattr(record, field.name) for record in records], field.type)
            for field in FrameRowTable.FRAME_FIELDS
        }

    def take(self, positions: Int64[np.ndarray, " num_rows"]) -> dict[str, pa.Array]:
        """The frame columns of some rows.

        Args:
            positions: Position of the frame of every row among the records.

        Returns:
            The columns by name.
        """
        indices = pa.array(positions, type=pa.int64())
        return {name: column.take(indices) for name, column in self._columns.items()}


def _to_arrow(values: Sequence[object], data_type: pa.DataType) -> pa.Array:
    """Build a column. Arrow builds a dictionary column only from its plain values."""
    if pa.types.is_dictionary(data_type):
        return pa.array(values, type=data_type.value_type).cast(data_type)
    return pa.array(values, type=data_type)


class FrameLog:
    """Collects the evaluated frames of this rank over an evaluation.

    Slots that only pad a streaming lane repeat a frame and are left out.
    """

    def __init__(self, stream_continuity: StreamContinuity | None) -> None:
        """Start an empty log.

        Args:
            stream_continuity: Rule by which the model keeps its memory from one frame to the
                next, when every batch position streams scene after scene. ``None`` for frames in
                any other order, which form no stream.
        """
        self._records: list[FrameRecord] = []
        self._stream_ids = None if stream_continuity is None else StreamIds(stream_continuity)
        self._covered_slices: dict[int, list[str]] = {}
        self._ttc_suites: dict[int, list[str]] = {}
        self._positions: dict[int, int] = {}
        self._columns: FrameColumns | None = None

    def add(
        self,
        lane: int,
        detection: Detection3DEvalFrame | None,
        segmentation: Segmentation3DEvalFrame | None = None,
    ) -> FrameRecord | None:
        """Add one frame of a batch.

        Args:
            lane: Batch position of the frame.
            detection: The frame as the detection metrics see it, ``None`` for a model that
                predicts no boxes.
            segmentation: The frame as the segmentation metrics see it, ``None`` for a model that
                segments no points. One of the two is needed.

        Returns:
            The record of the frame, ``None`` for a padding slot.

        Raises:
            ValueError: If the two tasks describe different frames, or if the frame carries no
                index, was added before, or is not later than the frame before it in its stream.
        """
        frame = segmentation if detection is None else detection
        if frame is None:
            raise ValueError("A frame needs the detection or the segmentation of a model.")
        if segmentation is not None:
            # The tables of both tasks name their frames by the same columns
            tasks = [(f.frame_id, f.scored, f.is_padding) for f in (frame, segmentation)]
            if tasks[0] != tasks[1]:
                raise ValueError(
                    f"Batch position {lane} holds (index, scored, padding) {tasks[0]} for the "
                    f"detection and {tasks[1]} for the segmentation, the tasks have to evaluate "
                    "the same frames."
                )
        if frame.is_padding:
            return None
        if frame.frame_id is None:
            raise ValueError(
                "The result files need the index of every frame in its split, the batch carries "
                "no sample_indices. The dataset sets them on the samples it serves."
            )
        if frame.frame_id in self._positions:
            raise ValueError(f"Frame {frame.frame_id} was evaluated twice on one rank.")
        meta = frame.frame_meta
        record = FrameRecord(
            frame_id=frame.frame_id,
            scene=None if meta is None else meta.scene_token,
            stream_id=(
                None
                if meta is None or self._stream_ids is None
                else self._stream_ids.advance(lane, meta)
            ),
            timestamp=None if meta is None else float(meta.timestamp),
            scored=frame.scored,
            num_predictions=(
                None if detection is None else int(detection.predictions.bboxes_3d.shape[0])
            ),
            num_gt=None if detection is None else int(detection.gt_boxes.shape[0]),
            num_points=None if segmentation is None else int(segmentation.coord.shape[0]),
            ego_pose=(
                None if meta is None else meta.ego2global.to(torch.float32).flatten().tolist()
            ),
            map_path=None if meta is None else meta.lanelet_map_path,
        )
        self._positions[record.frame_id] = len(self._records)
        self._records.append(record)
        self._columns = None
        return record

    def cover(self, covered_slice: str, frame_ids: Sequence[int]) -> None:
        """Note the frames a filtered slice of a suite covers.

        Args:
            covered_slice: The slice, as ``<suite>/<slice>``.
            frame_ids: Frames the filter covers.
        """
        for frame_id in frame_ids:
            self._covered_slices.setdefault(frame_id, []).append(covered_slice)

    def cover_ttc(self, suite: str, frame_ids: Sequence[int]) -> None:
        """Note the frames the collision provider of a suite covers.

        Args:
            suite: Log prefix of the suite.
            frame_ids: Frames whose scene has a map.
        """
        for frame_id in frame_ids:
            self._ttc_suites.setdefault(frame_id, []).append(suite)

    def select(self, frame_ids: Sequence[int]) -> FrameColumns:
        """The frame columns of some frames, for rows that name their frame by its position here.

        Args:
            frame_ids: The frames.

        Returns:
            The columns.
        """
        return FrameColumns([self._records[self._positions[frame_id]] for frame_id in frame_ids])

    def columns_of(self, frame_ids: Sequence[int]) -> dict[str, pa.Array]:
        """The frame columns of rows that name their frame by its id.

        Args:
            frame_ids: Frame of every row.

        Returns:
            The columns by name.
        """
        if self._columns is None:
            self._columns = FrameColumns(self._records)
        positions = np.fromiter(
            (self._positions[frame_id] for frame_id in frame_ids), np.int64, len(frame_ids)
        )
        return self._columns.take(positions)

    def write(self, writer: ResultWriter) -> None:
        """Write the ``frames`` table.

        Args:
            writer: Writer of the result files of this rank.
        """
        if not self._records:
            return
        name = pa.string()
        columns = FrameColumns(self._records).take(np.arange(len(self._records)))
        columns |= {
            "scored": pa.array([record.scored for record in self._records], pa.bool_()),
            "num_predictions": pa.array(
                [record.num_predictions for record in self._records], pa.int32()
            ),
            "num_gt": pa.array([record.num_gt for record in self._records], pa.int32()),
            "num_points": pa.array([record.num_points for record in self._records], pa.int32()),
            "covered_slices": pa.array(
                [self._covered_slices.get(record.frame_id, []) for record in self._records],
                pa.list_(name),
            ),
            "ttc_suites": pa.array(
                [self._ttc_suites.get(record.frame_id, []) for record in self._records],
                pa.list_(name),
            ),
            "ego_pose": pa.array(
                [record.ego_pose for record in self._records], pa.list_(pa.float32())
            ),
            "map_path": pa.array([record.map_path for record in self._records], name),
        }
        writer.write(FramesTable, columns)
