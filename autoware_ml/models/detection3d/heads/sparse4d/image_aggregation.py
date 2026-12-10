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

"""Image block of the Sparse4D decoder, the deformable aggregation over the camera pyramids.

The block reads the image features of a frame and nothing of its lidar features, which the
lidar block of the decoder reads. The two blocks share the instance features alone.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from autoware_ml.models.detection3d.heads.sparse4d.sampling_weights import keypoint_dropout
from autoware_ml.ops.deformable_aggregation.image_deformable_aggregation import (
    ImageFeatures,
    image_deformable_aggregation,
    project_key_points,
    unit_image_locations,
)

# Entries of the 3x4 projection of a camera, the input of the camera embedding
PROJECTION_DIM = 12
# The scaled time offset of a camera is clamped to this magnitude, a camera frame matched one
# or more periods away from the lidar frame would otherwise dwarf the usual offsets
MAX_SCALED_TIME_OFFSET = 2.0
# How the sampling weights read the time offset of a camera: an encoder of its own, or one more
# input of the encoder of the projection
TIME_OFFSET_EMBEDS = ("standalone", "mix")


def _embedding_encoder(in_dims: int, embed_dims: int) -> nn.Sequential:
    """Encoder of one per-camera quantity into an embedding the sampling weights read.

    Args:
        in_dims: Number of entries of the quantity.
        embed_dims: Instance feature dimension.

    Returns:
        The encoder, from ``(..., in_dims)`` to ``(..., embed_dims)``.
    """
    return nn.Sequential(
        nn.Linear(in_dims, embed_dims),
        nn.ReLU(inplace=True),
        nn.LayerNorm(embed_dims),
        nn.Linear(embed_dims, embed_dims),
        nn.ReLU(inplace=True),
        nn.LayerNorm(embed_dims),
    )


class ImageDeformableAggregation(nn.Module):
    """Sample the pyramid of every camera at the projected keypoints of the anchors.

    The deformable aggregation of Sparse4D (arXiv 2211.10581): the keypoints of an anchor
    project into every camera and read every stride of its pyramid bilinearly, and weights
    predicted from the instance fuse the samples over the cameras, the strides and the
    keypoints of every feature group. An embedding of the projection of a camera tells the
    weights of that camera which one it is.

    The cameras of a frame are not captured at the time of its lidar sweep, and an object moves
    between the two. With ``time_offset_embed`` the weights of a camera also know how far its
    image is from the time the anchors are placed at. ``standalone`` encodes the offset with an
    encoder of its own, like the projection, and adds it to the embedding of the camera. ``mix``
    appends the offset to the entries of the projection, so one encoder embeds the two together.

    The embedding reweights the samples and moves none. With ``time_offset_shift`` the keypoints
    of an anchor move in every camera by the velocity of the anchor times the offset of that
    camera, to where the object is when the camera takes its image. ``lidar2image`` holds the
    motion of the ego vehicle between the two times and not the motion of the object. The shift
    is of this block alone: the anchor stays at the time of the lidar frame, where the lidar
    block samples it and the boxes are labeled. The velocity is detached, the box loss trains
    it and the samples of the images do not.

    The samples are aggregated by :func:`image_deformable_aggregation`, on CUDA the kernel of
    Sparse4D over the flattened maps of every camera and stride.

    The weights normalize over the samples the cameras see. A keypoint behind a camera or
    outside its image reads zeros, and most anchors lie in one or two of the cameras, so a
    softmax over every sample would leave most of the weight on zeros. An anchor no camera
    sees gets no image features.
    """

    def __init__(
        self,
        *,
        embed_dims: int,
        image_channels: int,
        num_groups: int,
        num_levels: int,
        kps_generator: nn.Module,
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
        camera_embed: bool = True,
        time_offset_embed: str | None = None,
        time_offset_scale: float = 0.1,
        time_offset_shift: bool = False,
    ) -> None:
        """Initialize the image block.

        Args:
            embed_dims: Instance feature dimension.
            image_channels: Feature dimension of the image pyramid.
            num_groups: Number of feature groups sharing one weight.
            num_levels: Number of strides of the pyramid.
            kps_generator: Keypoint generator of the block, its own and not the one of the
                lidar block.
            proj_drop: Dropout on the output projection.
            attn_drop: Probability of dropping whole samples in training.
            camera_embed: Whether the weights of a camera read an embedding of its projection.
            time_offset_embed: How the weights of a camera read the time of its image against
                the lidar frame. ``standalone`` adds the embedding of an encoder of its own to
                the embedding of the projection, ``mix`` appends the offset to the projection
                the camera encoder reads, and None leaves the offset out.
            time_offset_scale: Seconds the time offset is divided by before it is encoded, the
                frame period puts the usual offsets within one.
            time_offset_shift: Whether the keypoints of an anchor move in every camera by its
                velocity times the time offset of the camera. Needs a keypoint generator with
                the ``velocity`` of the anchors.

        Raises:
            ValueError: If the image channels do not split into the groups, without a level,
                if the time offset scale is not positive, for an unknown ``time_offset_embed``
                for ``mix`` without the camera embedding it mixes into, or for
                ``time_offset_shift`` with a keypoint generator that has no velocity.
        """
        super().__init__()
        if image_channels % num_groups != 0:
            raise ValueError(
                f"image_channels {image_channels} not divisible by {num_groups} groups."
            )
        if num_levels < 1:
            raise ValueError(f"The image block samples at least one stride, got {num_levels}.")
        if time_offset_scale <= 0.0:
            raise ValueError(f"time_offset_scale must be positive, got {time_offset_scale}.")
        if time_offset_embed is not None and time_offset_embed not in TIME_OFFSET_EMBEDS:
            raise ValueError(
                f"time_offset_embed must be standalone, mix or None, got {time_offset_embed}."
            )
        if time_offset_embed == "mix" and not camera_embed:
            raise ValueError(
                "time_offset_embed mix appends the time offset to the camera embedding, set "
                "camera_embed."
            )
        if time_offset_shift and not hasattr(kps_generator, "velocity"):
            raise ValueError(
                "time_offset_shift moves the keypoints by the velocity of the anchors, the "
                f"keypoint generator {type(kps_generator).__name__} has none."
            )
        self.num_groups = num_groups
        self.num_levels = num_levels
        self.time_offset_embed = time_offset_embed
        self.time_offset_shift = time_offset_shift
        self.time_offset_scale = time_offset_scale
        self.kps_generator = kps_generator
        self.num_pts = kps_generator.num_pts
        self.attn_drop = attn_drop
        # The camera encoder of mix reads the time offset after the entries of the projection
        camera_dims = PROJECTION_DIM + (1 if time_offset_embed == "mix" else 0)
        self.camera_encoder = _embedding_encoder(camera_dims, embed_dims) if camera_embed else None
        self.time_offset_encoder = (
            _embedding_encoder(1, embed_dims) if time_offset_embed == "standalone" else None
        )
        self.weights_fc = nn.Linear(embed_dims, num_groups * num_levels * self.num_pts)
        self.output_proj = nn.Linear(image_channels, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop)
        nn.init.zeros_(self.weights_fc.weight)
        nn.init.zeros_(self.weights_fc.bias)

    def forward(
        self,
        instance_feature: torch.Tensor,
        anchor: torch.Tensor,
        anchor_embed: torch.Tensor,
        image_features: ImageFeatures,
    ) -> torch.Tensor:
        """Aggregate the image features of the cameras into the instance features.

        Args:
            instance_feature: Instance features ``(B, N, C)``.
            anchor: Anchor states ``(B, N, 10)`` in the lidar frame.
            anchor_embed: Anchor embeddings ``(B, N, C)``.
            image_features: Pyramid and projection of the cameras of the frame.

        Returns:
            Updated instance features ``(B, N, C)``.

        Raises:
            ValueError: If the pyramid does not have the strides of the block, or carries no
                time offsets for a block that embeds them or shifts by them.
        """
        levels = image_features.levels
        if len(levels) != self.num_levels:
            raise ValueError(
                f"The image block samples {self.num_levels} strides, got {len(levels)}."
            )
        reads_time_offsets = self.time_offset_embed is not None or self.time_offset_shift
        if reads_time_offsets and image_features.time_offsets is None:
            raise ValueError(
                "The image block reads the time offsets of the cameras, the image features "
                "carry none."
            )
        key_points = self.kps_generator(anchor, instance_feature)
        shifts = self._camera_shifts(anchor, image_features) if self.time_offset_shift else None
        # A camera sees a keypoint where it samples it, after the shift of that camera
        grid, visible = project_key_points(
            key_points if shifts is None else key_points[:, None] + shifts[:, :, :, None],
            image_features.lidar2image,
            image_features.image_size,
        )
        weights = self._weights(instance_feature + anchor_embed, image_features, visible)
        # The weights (B, N, V, L, P, G) in the order of the aggregation (B, N, P, V, L, G)
        features = image_deformable_aggregation(
            image_features.flattened, unit_image_locations(grid), weights.permute(0, 1, 4, 2, 3, 5)
        )
        features = features.to(instance_feature.dtype)
        return instance_feature + self.proj_drop(self.output_proj(features))

    def _camera_shifts(self, anchor: torch.Tensor, image_features: ImageFeatures) -> torch.Tensor:
        """Displacement of every anchor between the lidar frame and the image of every camera.

        Args:
            anchor: Anchor states ``(B, N, 10)`` in the lidar frame, at the time of its frame.
            image_features: Pyramid of the cameras of the frame, with their time offsets.

        Returns:
            The displacements ``(B, V, N, 3)`` in meters: the velocity of the anchor, detached,
            times the time offset of the camera, clamped as the embedding clamps it.
        """
        velocity = self.kps_generator.velocity(anchor).detach()
        offsets = self._scaled_time_offsets(image_features) * self.time_offset_scale
        return velocity[:, None] * offsets[:, :, None].to(velocity.dtype)

    def _weights(
        self, query: torch.Tensor, image_features: ImageFeatures, visible: torch.Tensor
    ) -> torch.Tensor:
        """Weights of every sample ``(B, N, V, L, P, G)``, normalized over the seen samples.

        Args:
            query: Instance features with the anchor embedding ``(B, N, C)``.
            image_features: Pyramid and projection of the cameras of the frame.
            visible: Whether every camera sees every keypoint ``(B, V, N, P)``.

        Returns:
            The weights, zero on the samples no camera sees.
        """
        batch_size, num_views, num_anchor, num_points = visible.shape
        query = query[:, :, None].expand(-1, -1, num_views, -1)
        # One vector per camera (B, V, C), the embeddings of its projection and its time offset
        embeddings = []
        if self.camera_encoder is not None:
            projection = image_features.normalized_projection().flatten(-2)
            if self.time_offset_embed == "mix":
                projection = torch.cat(
                    [projection, self._scaled_time_offsets(image_features)], dim=-1
                )
            embeddings.append(self.camera_encoder(projection))
        if self.time_offset_encoder is not None:
            embeddings.append(self.time_offset_encoder(self._scaled_time_offsets(image_features)))
        if embeddings:
            query = query + sum(embeddings)[:, None].to(query.dtype)
        logits = self.weights_fc(query).reshape(
            batch_size, num_anchor, num_views, self.num_levels, num_points, self.num_groups
        )
        # (B, V, N, P) to (B, N, V, 1, P, 1), a keypoint is seen in every stride of a camera
        seen = visible.permute(0, 2, 1, 3)[:, :, :, None, :, None]
        logits = logits.masked_fill(~seen, torch.finfo(logits.dtype).min)
        weights = logits.flatten(2, 4).softmax(dim=2) * seen.expand_as(logits).flatten(2, 4)
        weights = keypoint_dropout(weights, self.attn_drop, self.training)
        return weights.reshape(logits.shape)

    def _scaled_time_offsets(self, image_features: ImageFeatures) -> torch.Tensor:
        """Time offset of every camera as the input of an encoder ``(B, V, 1)``, in float32.

        Args:
            image_features: Pyramid of the cameras of the frame, with their time offsets.

        Returns:
            The offsets over ``time_offset_scale``, clamped to ``MAX_SCALED_TIME_OFFSET``.
        """
        scaled = image_features.time_offsets.float() / self.time_offset_scale
        return scaled.clamp(-MAX_SCALED_TIME_OFFSET, MAX_SCALED_TIME_OFFSET)[..., None]
