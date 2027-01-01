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

"""Cameras and image pyramids over the 8 m test scene of the Sparse4D fixtures.

The front camera sits 4 m behind the scene at its middle and looks along the x axis of the lidar
frame, so it sees the whole ``[0, 8] x [0, 8]`` m scene. The rear camera sits at the same place
and looks the other way, so it sees none of it.
"""

from __future__ import annotations

import torch

from autoware_ml.dataclasses.batch.detection3d import Detection3DGTBatch
from autoware_ml.dataclasses.models.detection3d.head_outputs import Sparse4DHeadOutputs
from autoware_ml.models.detection3d.heads.sparse4d.assigner import Sparse4DAssigner
from autoware_ml.models.detection3d.heads.sparse4d.banks.instance_bank import InstanceBank
from autoware_ml.models.detection3d.heads.sparse4d.criterion import Sparse4DCriterion
from autoware_ml.models.detection3d.heads.sparse4d.decoders.decoder import Sparse4DDecoderConfig
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth_encoders.denoising import (
    DenoisingQueryGenerator,
)
from autoware_ml.models.detection3d.heads.sparse4d.image_aggregation import Sparse4DImageConfig
from autoware_ml.models.detection3d.heads.sparse4d.sparse4d_head import (
    Sparse4DHead,
    Sparse4DTrackingConfig,
)
from autoware_ml.models.multi.sparse4d.tests.anchor_fixtures import fill_anchors
from autoware_ml.models.multi.sparse4d.tests.sparse4d_fixtures import make_anchor
from autoware_ml.ops.deformable_aggregation.image_deformable_aggregation import ImageFeatures

IMAGE_SIZE = (16, 32)
IMAGE_STRIDES = (4, 8)
IMAGE_CHANNELS = 32
CAMERA_POSITION = (-4.0, 4.0, 0.0)
FOCAL_LENGTH = 16.0


def lidar2image(forward: float = 1.0) -> torch.Tensor:
    """Lidar frame to pixel matrix of a camera at ``CAMERA_POSITION`` looking along ``x``.

    Args:
        forward: 1 for the front camera looking along ``+x``, -1 for the rear one.

    Returns:
        The matrix ``(4, 4)``: the optical axis is ``forward * x``, the image ``x`` axis points
        to the right of it and the image ``y`` axis down.
    """
    height, width = IMAGE_SIZE
    rotation = torch.tensor(
        [[0.0, -forward, 0.0], [0.0, 0.0, -1.0], [forward, 0.0, 0.0]], dtype=torch.float32
    )
    lidar2cam = torch.eye(4)
    lidar2cam[:3, :3] = rotation
    lidar2cam[:3, 3] = -rotation @ torch.tensor(CAMERA_POSITION)
    intrinsics = torch.eye(4)
    intrinsics[0, 0] = intrinsics[1, 1] = FOCAL_LENGTH
    # The optical axis meets the image at its middle, half a pixel before the pixel center
    intrinsics[0, 2] = width / 2.0 - 0.5
    intrinsics[1, 2] = height / 2.0 - 0.5
    return intrinsics @ lidar2cam


def image_features(
    batch_size: int = 1, views: tuple[float, ...] = (1.0, -1.0), seed: int = 0
) -> ImageFeatures:
    """Random pyramid of the cameras over the test scene, with features that track gradients."""
    generator = torch.Generator().manual_seed(seed)
    height, width = IMAGE_SIZE
    levels = tuple(
        torch.randn(
            (batch_size, len(views), IMAGE_CHANNELS, height // stride, width // stride),
            generator=generator,
        ).requires_grad_(True)
        for stride in IMAGE_STRIDES
    )
    projection = torch.stack([lidar2image(forward) for forward in views])
    return ImageFeatures(
        levels=levels,
        strides=IMAGE_STRIDES,
        lidar2image=projection[None].repeat(batch_size, 1, 1, 1),
        image_size=IMAGE_SIZE,
    )


def build_camera_head(
    time_offset_embed: str | None = None,
    time_offset_shift: bool = False,
    detach_sampling_anchor: bool = False,
    num_temp_instances: int = 2,
    denoising: DenoisingQueryGenerator | None = None,
) -> Sparse4DHead:
    """Return a small camera Sparse4D head over the test scene, its anchors filled."""
    torch.manual_seed(0)
    return fill_anchors(
        Sparse4DHead(
            num_classes=2,
            embed_dims=32,
            instance_bank=InstanceBank(
                num_anchor=8,
                embed_dims=32,
                anchor=make_anchor(),
                num_temp_instances=num_temp_instances,
            ),
            tracking=Sparse4DTrackingConfig(min_observed_points=1, track_birth_score=0.0),
            assigner=Sparse4DAssigner(),
            criterion=Sparse4DCriterion(),
            decoder=Sparse4DDecoderConfig(
                num_decoder=2,
                num_heads=4,
                num_groups=4,
                feedforward_channels=64,
                num_learnable_pts=2,
            ),
            num_output=8,
            denoising=denoising,
            image=Sparse4DImageConfig(
                strides=IMAGE_STRIDES,
                channels=IMAGE_CHANNELS,
                time_offset_embed=time_offset_embed,
                time_offset_shift=time_offset_shift,
                detach_sampling_anchor=detach_sampling_anchor,
            ),
        )
    )


def forward_camera_frame(
    head: Sparse4DHead,
    images: ImageFeatures,
    timestamp: float = 100.0,
    gt_detections: Detection3DGTBatch | None = None,
) -> Sparse4DHeadOutputs:
    """Run a camera head on one frame of every lane, each lane streaming its own scene."""
    batch_size = images.batch_size
    return head(
        None,
        timestamps_seconds=torch.full((batch_size,), timestamp, dtype=torch.float64),
        lidar2global=torch.eye(4, dtype=torch.float64).repeat(batch_size, 1, 1),
        scene_tokens=[f"scene_{lane}" for lane in range(batch_size)],
        gt_detections=gt_detections,
        image_features=images,
    )
