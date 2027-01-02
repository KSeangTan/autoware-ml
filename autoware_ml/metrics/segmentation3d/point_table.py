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

"""Rows of the ``segmentation_points`` table."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import torch

from autoware_ml.metrics.eval_output import Segmentation3DEvalFrame
from autoware_ml.metrics.results.frame_log import FrameColumns, FrameRecord
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.metrics.segmentation3d.schemas import SegmentationPointsTable


class PointTableWriter:
    """Writes the points of some scenes to ``segmentation_points``."""

    def __init__(
        self, writer: ResultWriter, class_names: tuple[str, ...] | None, scenes: Sequence[str]
    ) -> None:
        """Keep what every batch shares.

        Args:
            writer: Writer of the result files of this rank.
            class_names: Class names in label order, ``None`` for a suite without names.
            scenes: Scenes whose points are written.
        """
        self._writer = writer
        self._class_names = class_names
        self._scenes = frozenset(scenes)

    def append(self, frames: Sequence[tuple[FrameRecord, Segmentation3DEvalFrame]]) -> None:
        """Write every point of the frames that belong to the scenes.

        Args:
            frames: The frames with their records.

        Raises:
            ValueError: If a frame names no scene.
        """
        for record, frame in frames:
            if record.scene is None:
                raise ValueError(
                    "evaluation.point_table_scenes picks the frames by their scene, the dataset "
                    "attaches no frame metadata that names it."
                )
            if record.scene in self._scenes:
                self._append_frame(record, frame)

    def _append_frame(self, record: FrameRecord, frame: Segmentation3DEvalFrame) -> None:
        num_points = len(frame.pred)
        coord = self._to_numpy(frame.coord[:, :3].to(torch.float32))
        columns = {
            **FrameColumns([record]).take(np.zeros(num_points, dtype=np.int64)),
            "point_id": pa.array(np.arange(num_points, dtype=np.int32)),
            **{name: pa.array(coord[:, index]) for index, name in enumerate("xyz")},
            **self._label_columns("gt", self._to_numpy(frame.target)),
            **self._label_columns("pred", self._to_numpy(frame.pred)),
        }
        if frame.scores is not None:
            pred = frame.pred.long()
            # A prediction outside the classes has no probability
            outside = (pred < 0) | (pred >= frame.scores.shape[1])
            confidence = frame.scores.gather(1, pred.masked_fill(outside, 0).unsqueeze(1))
            columns["confidence"] = pa.array(
                self._to_numpy(confidence.squeeze(1)), mask=self._to_numpy(outside)
            )
        self._writer.append(SegmentationPointsTable, columns)

    @staticmethod
    def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().cpu().numpy()

    def _label_columns(self, side: str, labels: np.ndarray) -> dict[str, pa.Array]:
        """The labels of one side with their names, null outside the classes."""
        columns = {f"{side}_label": pa.array(labels, pa.int32())}
        if self._class_names is not None:
            outside = (labels < 0) | (labels >= len(self._class_names))
            columns[f"{side}_class"] = pa.DictionaryArray.from_arrays(
                pa.array(labels, pa.int32(), mask=outside), pa.array(self._class_names, pa.string())
            )
        return columns
