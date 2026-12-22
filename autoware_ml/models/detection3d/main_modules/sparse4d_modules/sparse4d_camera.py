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

"""Camera branch of the Sparse4D detector."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path

from jaxtyping import Float32
import torch
import torch.nn as nn

from autoware_ml.models.common.multiview_image_encoder import encode_multiview_pyramid
from autoware_ml.ops.deformable_aggregation.image_deformable_aggregation import ImageFeatures

logger = logging.getLogger(__name__)

# Prefix of the camera branch in the state dict of a Sparse4D detector
CAMERA_NETWORK_PREFIX = "camera_network."


class Sparse4DCamera(nn.Module):
    """Encode multiview images into the feature pyramid the Sparse4D head samples.

    The branch owns the whole camera path, the image backbone and the neck, and keeps every
    stride of the neck. It lifts nothing into BEV: the head projects its keypoints into the
    cameras and reads the pyramid there, so the image features stay apart from the BEV map of
    the lidar branch up to the instance features.
    """

    def __init__(
        self,
        img_backbone: nn.Module,
        img_neck: nn.Module,
        feature_strides: Sequence[int],
        weights: str | Path | None = None,
    ) -> None:
        """Initialize the camera branch.

        Args:
            img_backbone: Image backbone run on every camera.
            img_neck: Image neck returning one map per stride.
            feature_strides: Stride of every map of the neck against the images, finest first.
            weights: Checkpoint the backbone and the neck start from, see
                :meth:`load_weights`. None keeps their own initialization.

        Raises:
            ValueError: If no stride is given.
        """
        super().__init__()
        if len(feature_strides) == 0:
            raise ValueError("The camera branch needs the strides of its neck maps.")
        self.img_backbone = img_backbone
        self.img_neck = img_neck
        self.feature_strides = tuple(int(stride) for stride in feature_strides)
        if weights is not None:
            self.load_weights(weights)

    def load_weights(self, weights: str | Path) -> None:
        """Load the image backbone and the neck from a checkpoint of a camera branch.

        The checkpoint is a state dict, bare or under ``state_dict``, whose keys name the
        backbone and the neck as this branch does (``img_backbone.*``, ``img_neck.*``) or as a
        Sparse4D detector does (``camera_network.img_backbone.*``). Its other keys, the head
        of a detector, are left out. The load is strict: every parameter and buffer of the
        backbone and of the neck comes from the checkpoint, so it replaces any weights the
        backbone loaded on its own.

        Args:
            weights: Path of the checkpoint.

        Raises:
            FileNotFoundError: If the checkpoint does not exist.
            ValueError: If the checkpoint holds no key of the backbone or of the neck.
            RuntimeError: If the checkpoint does not match the backbone and the neck.
        """
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Camera branch weights {path} do not exist.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("state_dict", checkpoint)
        branch_state_dict = {
            key.removeprefix(CAMERA_NETWORK_PREFIX): value for key, value in state_dict.items()
        }
        branch_state_dict = {
            key: value
            for key, value in branch_state_dict.items()
            if key.startswith(("img_backbone.", "img_neck."))
        }
        if not branch_state_dict:
            raise ValueError(f"{path} holds no img_backbone or img_neck weights.")
        self.load_state_dict(branch_state_dict, strict=True)
        logger.info(
            "Loaded %d tensors of the image backbone and neck from %s.",
            len(branch_state_dict),
            path,
        )

    def forward(
        self,
        image_batch: Float32[torch.Tensor, "batch_size num_cams 3 height width"],
        lidar2images: Float32[torch.Tensor, "batch_size num_cams 4 4"],
        time_offsets: Float32[torch.Tensor, "batch_size num_cams"] | None = None,
    ) -> ImageFeatures:
        """Encode multiview images into the pyramid of every camera.

        Args:
            image_batch: Multiview images ``(B, V, 3, H, W)``.
            lidar2images: Lidar frame to pixel matrices of those images, with the lidar and the
                image augmentations folded in.
            time_offsets: Capture time of every image against the time of the lidar frame in
                seconds, None when unknown.

        Returns:
            The pyramid with the projection that places it.

        Raises:
            ValueError: If the neck does not return one map per stride.
        """
        levels = encode_multiview_pyramid(self.img_backbone, self.img_neck, image_batch)
        if len(levels) != len(self.feature_strides):
            raise ValueError(
                f"The image neck returned {len(levels)} maps for the strides "
                f"{self.feature_strides}."
            )
        return ImageFeatures(
            levels=levels,
            strides=self.feature_strides,
            lidar2image=lidar2images,
            image_size=(image_batch.shape[-2], image_batch.shape[-1]),
            time_offsets=time_offsets,
        )
