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

"""The points of one frame, as the point metrics read them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
from jaxtyping import Bool, Float, Int, Shaped
from pydantic import BaseModel, ConfigDict, model_validator

from autoware_ml.metrics.eval_output import MIN_BOX_PARAMS
from autoware_ml.metrics.segmentation3d.confusion import class_name_token


class FramePoints(BaseModel):
    """
    The points of one frame, with the detection ground truth boxes of that frame.

    Attributes:
      coord: Point coordinates in the frame of the points, ``x``, ``y``, ``z`` first.
      pred: Predicted class of every point.
      target: Ground truth class of every point, the ignore index included.
      confidence: Probability the model gives the reported class of every point.
      entropy: Predictive entropy of every point normalized to ``[0, 1]``.
      gt_boxes: Detection ground truth boxes of the frame, 7 or more parameters each. Empty
        for a frame without objects.
      gt_box_labels: Class index of every detection ground truth box.
    """

    model_config = ConfigDict(frozen=True, strict=True, arbitrary_types_allowed=True)

    coord: Float[np.ndarray, "num_points num_coord"]
    pred: Int[np.ndarray, " num_points"]
    target: Int[np.ndarray, " num_points"]
    confidence: Float[np.ndarray, " num_points"]
    entropy: Float[np.ndarray, " num_points"]
    gt_boxes: Float[np.ndarray, "num_gt_boxes num_box_params"]
    gt_box_labels: Int[np.ndarray, " num_gt_boxes"]

    @model_validator(mode="after")
    def _check_points_and_boxes(self) -> FramePoints:
        """Check that every per-point array describes the same points, and the boxes agree."""
        num_points = self.coord.shape[0]
        if self.coord.shape[1] < 3:
            raise ValueError(
                f"coord needs x, y and z per point, got {self.coord.shape[1]} columns."
            )
        for name, array in (
            ("pred", self.pred),
            ("target", self.target),
            ("confidence", self.confidence),
            ("entropy", self.entropy),
        ):
            if array.shape[0] != num_points:
                raise ValueError(
                    f"{name} carries {array.shape[0]} rows for {num_points} points, every "
                    "per-point array must describe the same points."
                )
        if self.gt_boxes.shape[1] < MIN_BOX_PARAMS:
            raise ValueError(
                f"gt_boxes need at least {MIN_BOX_PARAMS} parameters per box, got "
                f"{self.gt_boxes.shape[1]}."
            )
        if self.gt_box_labels.shape[0] != self.gt_boxes.shape[0]:
            raise ValueError(
                f"gt_box_labels describe {self.gt_box_labels.shape[0]} boxes, gt_boxes "
                f"{self.gt_boxes.shape[0]}."
            )
        return self

    @classmethod
    def empty(cls) -> Self:
        """A frame without a point or a box."""
        return cls(
            coord=np.zeros((0, 3), dtype=np.float32),
            pred=np.zeros(0, dtype=np.int64),
            target=np.zeros(0, dtype=np.int64),
            confidence=np.zeros(0, dtype=np.float32),
            entropy=np.zeros(0, dtype=np.float32),
            gt_boxes=np.zeros((0, MIN_BOX_PARAMS), dtype=np.float32),
            gt_box_labels=np.zeros(0, dtype=np.int64),
        )

    def select(
        self, points: Bool[np.ndarray, " num_points"], boxes: Bool[np.ndarray, " num_gt_boxes"]
    ) -> Self:
        """The frame with some of its points and boxes.

        The arrays are read only: where nothing is left out they are those of this frame, which
        every metric reads.

        Args:
            points: Mask of the points to keep.
            boxes: Mask of the boxes to keep.

        Returns:
            The frame. It skips the validation, a mask keeps every dtype and rank.
        """
        return type(self).model_construct(
            coord=self._keep(self.coord, points),
            pred=self._keep(self.pred, points),
            target=self._keep(self.target, points),
            confidence=self._keep(self.confidence, points),
            entropy=self._keep(self.entropy, points),
            gt_boxes=self._keep(self.gt_boxes, boxes),
            gt_box_labels=self._keep(self.gt_box_labels, boxes),
        )

    @staticmethod
    def _keep(
        array: Shaped[np.ndarray, "num_rows ..."], mask: Bool[np.ndarray, " num_rows"]
    ) -> Shaped[np.ndarray, "num_kept ..."]:
        """The read-only rows of a mask, not copied when it keeps all of them."""
        kept = array.view() if mask.all() else array[mask]
        kept.flags.writeable = False
        return kept


@dataclass(frozen=True)
class PointTaxonomy:
    """Classes the points of a suite are labelled with.

    Attributes:
        num_classes: Number of classes.
        ignore_index: Target value excluded from evaluation.
        class_names: Class names in index order, or ``None``.
    """

    num_classes: int
    ignore_index: int
    class_names: tuple[str, ...] | None

    def valid_points(self, frame: FramePoints) -> Bool[np.ndarray, " num_points"]:
        """Mask of the points with a target and a prediction among the classes.

        Args:
            frame: The frame.

        Returns:
            The mask, false for an ignored point.
        """
        return (
            (frame.target != self.ignore_index)
            & (frame.target >= 0)
            & (frame.target < self.num_classes)
            & (frame.pred >= 0)
            & (frame.pred < self.num_classes)
        )

    def class_token(self, index: int) -> str:
        """Per-class key token, ``class_{index}`` when the classes carry no names.

        Args:
            index: Class index.

        Returns:
            The class token.
        """
        return class_name_token(index, self.class_names)
