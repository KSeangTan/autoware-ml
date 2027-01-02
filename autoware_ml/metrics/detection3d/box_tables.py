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

"""Rows of the ``bbox_predictions`` and ``bbox_gt`` tables."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Float32

from autoware_ml.metrics.detection3d.schemas import BoxGroundTruthTable, BoxPredictionsTable
from autoware_ml.metrics.eval_output import Detection3DEvalFrame
from autoware_ml.metrics.results.frame_log import FrameColumns, FrameRecord
from autoware_ml.metrics.results.writer import ResultWriter

_BOX_COLUMNS = ("x", "y", "z", "length", "width", "height", "yaw")
_VELOCITY_COLUMNS = ("vx", "vy")


class BoxTableWriter:
    """Writes the boxes of this rank to ``bbox_predictions`` and ``bbox_gt``."""

    def __init__(self, writer: ResultWriter, class_names: tuple[str, ...] | None) -> None:
        """Keep what every batch shares.

        Args:
            writer: Writer of the result files of this rank.
            class_names: Class names in label order, ``None`` for a suite without names.
        """
        self._writer = writer
        self._class_names = class_names

    def append(self, frames: Sequence[tuple[FrameRecord, Detection3DEvalFrame]]) -> None:
        """Write every box of some frames, before any filter of a suite.

        Args:
            frames: The frames with their records.
        """
        if not frames:
            return
        info = FrameColumns([record for record, _ in frames])
        evaluated = [frame for _, frame in frames]
        self._writer.append(
            BoxPredictionsTable,
            {
                **self._box_columns(
                    info,
                    "pred_id",
                    [frame.predictions.bboxes_3d for frame in evaluated],
                    [frame.predictions.labels_3d for frame in evaluated],
                ),
                "score": pa.array(
                    self._join([frame.predictions.scores_3d for frame in evaluated]).astype(
                        np.float32
                    )
                ),
            },
        )
        columns = self._box_columns(
            info,
            "gt_id",
            [frame.gt_boxes for frame in evaluated],
            [frame.gt_labels for frame in evaluated],
        )
        for name, values in (
            ("num_points", [frame.gt_num_points for frame in evaluated]),
            ("instance_id", [frame.gt_instance_ids for frame in evaluated]),
        ):
            if all(value is not None for value in values):
                columns[name] = pa.array(self._join(values))
        self._writer.append(BoxGroundTruthTable, columns)

    @staticmethod
    def _join(tensors: Sequence[torch.Tensor]) -> np.ndarray:
        return torch.cat([tensor.detach() for tensor in tensors]).cpu().numpy()

    def _box_columns(
        self,
        info: FrameColumns,
        id_column: str,
        boxes: Sequence[Float32[torch.Tensor, "num_boxes num_box_params"]],
        labels: Sequence[torch.Tensor],
    ) -> dict[str, pa.Array]:
        """The columns both tables share."""
        counts = [len(frame_boxes) for frame_boxes in boxes]
        rows = self._join(boxes)
        label_ids = self._join(labels)
        names = _BOX_COLUMNS
        if rows.shape[1] >= len(_BOX_COLUMNS) + len(_VELOCITY_COLUMNS):
            names += _VELOCITY_COLUMNS
        columns = {
            **info.take(np.repeat(np.arange(len(boxes)), counts)),
            id_column: pa.array(
                np.concatenate([np.arange(count, dtype=np.int32) for count in counts]), pa.int32()
            ),
            "label": pa.array(label_ids, pa.int32()),
            **{name: pa.array(rows[:, index]) for index, name in enumerate(names)},
        }
        if self._class_names is not None:
            # A predicted label outside the classes has no name
            outside = (label_ids < 0) | (label_ids >= len(self._class_names))
            columns["class_name"] = pa.DictionaryArray.from_arrays(
                pa.array(label_ids, pa.int32(), mask=outside),
                pa.array(self._class_names, pa.string()),
            )
        return columns
