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

"""Deformable aggregation of multi-view image pyramids at projected keypoints.

The deformable aggregation of Sparse4D (arXiv 2211.10581) with the interface of its CUDA
operator: the maps of every camera and stride are flattened into the rows of one tensor, the
keypoints of every anchor are placed in every camera over the unit image, and one weight per
sample and feature group fuses what they read. On CUDA a kernel computes it without storing
the samples, on the CPU the same sum is taken from one ``grid_sample`` per map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import torch
import torch.nn.functional as F
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.onnx.symbolic_helper import _get_tensor_sizes

try:
    from . import image_deformable_aggregation_ext
except ImportError:
    # The extension is built with the project, see autoware_ml/ops/README.md
    image_deformable_aggregation_ext = None

# A keypoint closer to the image plane than this, or behind it, is not seen by the camera
MIN_DEPTH = 0.1
# Where the keypoints a camera does not see are sent to, outside the ``[-1, 1]`` of the image
OUTSIDE = -2.0


@dataclass(frozen=True)
class FlatImageFeatures:
    """Maps of every camera and stride of a frame as the rows of one tensor.

    The layout the aggregation indexes: the cells of a map follow each other row by row, the
    maps of a camera from the finest stride to the coarsest, and the cameras one after the
    other.

    Attributes:
        features: Cells of every map ``(B, F, C)`` in float32, ``F`` the cells of a frame.
        spatial_shapes: ``(height, width)`` of the map of every camera and stride ``(V, L, 2)``
            in int32.
        level_start_index: Row of the first cell of every map in ``features`` ``(V, L)`` in
            int32.
    """

    features: torch.Tensor
    spatial_shapes: torch.Tensor
    level_start_index: torch.Tensor


@dataclass(frozen=True)
class ImageFeatures:
    """Feature pyramid of every camera of a frame with the projection that places it.

    The image features of a head, kept apart from its lidar features: the pyramid of the camera
    branch, from the finest stride to the coarsest, and the matrices that take a point of the
    lidar frame to a pixel of the images the pyramid was computed on.

    Attributes:
        levels: One map ``(B, V, C, H / stride, W / stride)`` per stride, finest first.
        strides: Stride of every level against the images.
        lidar2image: Lidar frame to pixel matrices ``(B, V, 4, 4)`` of those images, with the
            lidar and the image augmentations folded in.
        image_size: ``(height, width)`` of the images.
        time_offsets: Capture time of every image against the time of the lidar frame
            ``(B, V)`` in seconds, positive for an image taken after it. None when unknown.
    """

    levels: tuple[torch.Tensor, ...]
    strides: tuple[int, ...]
    lidar2image: torch.Tensor
    image_size: tuple[int, int]
    time_offsets: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Check the pyramid against its strides.

        Raises:
            ValueError: If the levels do not match the strides, the cameras or the image size,
                or the time offsets the cameras.
        """
        if len(self.levels) == 0 or len(self.levels) != len(self.strides):
            raise ValueError(
                f"The image pyramid needs one level per stride, got {len(self.levels)} levels "
                f"and strides {self.strides}."
            )
        if list(self.strides) != sorted(set(self.strides)):
            raise ValueError(f"The image strides must rise from the finest, got {self.strides}.")
        height, width = self.image_size
        views = self.lidar2image.shape[:2]
        if self.time_offsets is not None and tuple(self.time_offsets.shape) != tuple(views):
            raise ValueError(
                f"The time offsets must be (B, V) over the {tuple(views)} cameras of "
                f"lidar2image, got {tuple(self.time_offsets.shape)}."
            )
        for level, stride in zip(self.levels, self.strides, strict=True):
            expected = (math.ceil(height / stride), math.ceil(width / stride))
            if level.dim() != 5 or tuple(level.shape[:2]) != tuple(views):
                raise ValueError(
                    f"The level of stride {stride} must be (B, V, C, H, W) over the "
                    f"{tuple(views)} cameras of lidar2image, got {tuple(level.shape)}."
                )
            if tuple(level.shape[-2:]) != expected:
                raise ValueError(
                    f"The level of stride {stride} over {height}x{width} images must be "
                    f"{expected[0]}x{expected[1]}, got {tuple(level.shape[-2:])}."
                )

    @property
    def batch_size(self) -> int:
        """Number of frames."""
        return self.levels[0].shape[0]

    @cached_property
    def flattened(self) -> FlatImageFeatures:
        """The pyramid as the rows of one tensor, flattened once for every block that reads it.

        The aggregation computes in float32 whatever the autocast of the camera branch.
        """
        num_views = self.lidar2image.shape[1]
        # (B, V, C, H, W) to (B, V, H * W, C), then the strides of a camera after each other
        rows = [level.flatten(3).transpose(2, 3) for level in self.levels]
        features = torch.cat(rows, dim=2).flatten(1, 2).float().contiguous()
        device = features.device
        shapes = torch.tensor(
            [tuple(level.shape[-2:]) for level in self.levels], dtype=torch.int32, device=device
        )
        cells = shapes.prod(dim=1)
        # Rows of the strides before a map in its camera, and of the cameras before it
        level_offsets = cells.cumsum(dim=0) - cells
        camera_offsets = torch.arange(num_views, dtype=torch.int32, device=device) * cells.sum()
        return FlatImageFeatures(
            features=features,
            spatial_shapes=shapes[None].expand(num_views, -1, -1).contiguous(),
            level_start_index=(camera_offsets[:, None] + level_offsets[None]).int().contiguous(),
        )

    def normalized_projection(self) -> torch.Tensor:
        """Projection of every camera onto the unit image ``(B, V, 3, 4)``, in float32.

        The pixel rows of ``lidar2image`` divided by the image size, so the matrix does not
        change with the resolution the images were resized to.
        """
        height, width = self.image_size
        projection = self.lidar2image[..., :3, :].float()
        scale = projection.new_tensor([1.0 / width, 1.0 / height, 1.0])
        return projection * scale[:, None]


def project_key_points(
    key_points: torch.Tensor, lidar2image: torch.Tensor, image_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project metric keypoints into every camera as a ``grid_sample`` grid.

    The projection computes in float32 whatever the autocast of the caller, half precision
    holds a pixel of a megapixel image only to about a pixel. A pixel center sits on the
    integer pixel coordinate, so the grid takes it half a pixel in.

    Args:
        key_points: Keypoints in the lidar frame ``(B, N, P, 3)``, or the keypoints of every
            camera ``(B, V, N, P, 3)``.
        lidar2image: Lidar frame to pixel matrices ``(B, V, 4, 4)``.
        image_size: ``(height, width)`` of the images.

    Returns:
        The grid ``(B, V, N, P, 2)`` as ``(x, y)`` in ``[-1, 1]`` over the image, and whether
        the camera sees every keypoint ``(B, V, N, P)``: in front of it and inside the image.
        The keypoints a camera does not see sit outside the image, where a sample reads zeros.
    """
    height, width = image_size
    with torch.autocast(device_type=key_points.device.type, enabled=False):
        points = key_points.float()
        homogeneous = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)
        equation = "bvij,bnpj->bvnpi" if points.dim() == 4 else "bvij,bvnpj->bvnpi"
        projected = torch.einsum(equation, lidar2image.float()[..., :3, :], homogeneous)
        depth = projected[..., 2]
        in_front = depth > MIN_DEPTH
        pixels = projected[..., :2] / depth.clamp(min=MIN_DEPTH)[..., None]
        size = pixels.new_tensor([width, height])
        grid = (pixels + 0.5) / size * 2.0 - 1.0
        visible = in_front & (grid.abs() < 1.0).all(dim=-1)
        grid = torch.where(visible[..., None], grid, torch.full_like(grid, OUTSIDE))
    return grid, visible


def unit_image_locations(grid: torch.Tensor) -> torch.Tensor:
    """Turn the grid of :func:`project_key_points` into the locations the aggregation reads.

    Args:
        grid: Keypoints in every camera ``(B, V, N, P, 2)`` in ``[-1, 1]`` over the image.

    Returns:
        The keypoints ``(B, N, P, V, 2)`` as ``(x, y)`` in ``[0, 1]`` over the image. The
        keypoints a camera does not see stay outside it.
    """
    return (grid.permute(0, 2, 3, 1, 4) + 1.0) * 0.5


def _aggregate_maps(
    features: torch.Tensor,
    spatial_shapes: torch.Tensor,
    level_start_index: torch.Tensor,
    sampling_locations: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """The aggregation with one ``grid_sample`` per map, what the CUDA kernel computes."""
    batch_size, num_anchor, num_points, num_views, num_levels, num_groups = weights.shape
    channels = features.shape[2]
    inside = ((sampling_locations > 0.0) & (sampling_locations < 1.0)).all(dim=-1)
    grid = torch.where(inside[..., None], sampling_locations * 2.0 - 1.0, OUTSIDE)
    output = features.new_zeros((batch_size, num_anchor, num_groups, channels // num_groups))
    for view in range(num_views):
        for level in range(num_levels):
            height, width = spatial_shapes[view, level].tolist()
            start = int(level_start_index[view, level])
            feature_map = features[:, start : start + height * width].reshape(
                batch_size, height, width, channels
            )
            sampled = F.grid_sample(
                feature_map.permute(0, 3, 1, 2),
                grid[:, :, :, view],
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            # (B, C, N, P) to (B, N, P, G, C / G)
            sampled = sampled.permute(0, 2, 3, 1).reshape(
                batch_size, num_anchor, num_points, num_groups, channels // num_groups
            )
            output = output + (sampled * weights[:, :, :, view, level, :, None]).sum(dim=2)
    return output.reshape(batch_size, num_anchor, channels)


def _contiguous(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """A tensor as the kernels read it. One of the dtype is not cast, a cast is an ONNX node."""
    return (tensor if tensor.dtype == dtype else tensor.to(dtype)).contiguous()


class _ImageDeformableAggregationCuda(Function):
    """Bridge the CUDA kernels of the aggregation into autograd."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        sampling_locations: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate with the forward kernel and keep the inputs for the backward one."""
        ctx.save_for_backward(
            features, spatial_shapes, level_start_index, sampling_locations, weights
        )
        return image_deformable_aggregation_ext.image_deformable_aggregation_forward(
            features, spatial_shapes, level_start_index, sampling_locations, weights
        )

    @staticmethod
    @once_differentiable
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        """Gradients of the features, the sampling locations and the weights."""
        features, spatial_shapes, level_start_index, sampling_locations, weights = ctx.saved_tensors
        grad_features = torch.zeros_like(features)
        grad_sampling_locations = torch.zeros_like(sampling_locations)
        grad_weights = torch.zeros_like(weights)
        image_deformable_aggregation_ext.image_deformable_aggregation_backward(
            features,
            spatial_shapes,
            level_start_index,
            sampling_locations,
            weights,
            grad_output.float().contiguous(),
            grad_features,
            grad_sampling_locations,
            grad_weights,
        )
        return grad_features, None, None, grad_sampling_locations, grad_weights


class _ImageDeformableAggregationExport(Function):
    """Bridge the aggregation into one ONNX node."""

    @staticmethod
    def symbolic(
        g: torch.Graph,
        features: torch.Value,
        spatial_shapes: torch.Value,
        level_start_index: torch.Value,
        sampling_locations: torch.Value,
        weights: torch.Value,
    ) -> torch.Value:
        """Emit ``autoware::ImageDeformableAggregation`` with the inputs of the CUDA kernel."""
        output = g.op(
            "autoware::ImageDeformableAggregation",
            features,
            spatial_shapes,
            level_start_index,
            sampling_locations,
            weights,
            outputs=1,
        )
        feature_shape = _get_tensor_sizes(features)
        location_shape = _get_tensor_sizes(sampling_locations)
        output.setType(
            features.type().with_sizes([feature_shape[0], location_shape[1], feature_shape[2]])
        )
        return output

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        features: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
        sampling_locations: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Run the aggregation in eager mode, it traces the export shapes."""
        return _aggregate_maps(
            features, spatial_shapes, level_start_index, sampling_locations, weights
        )


def image_deformable_aggregation(
    features: FlatImageFeatures, sampling_locations: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Aggregate the maps of every camera and stride at the keypoints of every anchor.

    A keypoint strictly inside the unit image of a camera reads every stride of that camera
    bilinearly, with the center of a cell half a cell in and zeros past the border of the map.
    The samples are summed with their weights per feature group, the channels of a group
    following each other. A keypoint outside the unit image of a camera reads nothing there.

    The aggregation computes in float32. On CUDA the kernels adapted from Sparse4D compute it
    without storing the samples and give the gradients of the features, the locations and the
    weights. On the CPU it is one ``grid_sample`` per map. During ONNX export it is one
    ``autoware::ImageDeformableAggregation`` node with the inputs of the kernels.

    Args:
        features: Flattened maps of every camera and stride, see :class:`FlatImageFeatures`.
        sampling_locations: Keypoints in every camera ``(B, N, P, V, 2)`` as ``(x, y)`` over
            the unit image, see :func:`unit_image_locations`. They have no axis of the strides,
            a keypoint sits at the same place of the unit image on every stride of a camera.
        weights: Sampling weights ``(B, N, P, V, L, G)``, one per sample and feature group:

            - ``B``: frames of the batch.
            - ``N``: anchors of a frame.
            - ``P``: keypoints of an anchor.
            - ``V``: cameras.
            - ``L``: strides of the pyramid of a camera.
            - ``G``: feature groups, the channels split into ``G`` runs that share a weight.

            ``weights[b, n, p, v, l, g]`` is what anchor ``n`` of frame ``b`` takes of keypoint
            ``p`` in camera ``v`` at stride ``l`` for the channels of group ``g``. The output
            sums the samples over ``P``, ``V`` and ``L``. The weights are used as they are, the
            caller normalizes them.

    Returns:
        Aggregated features ``(B, N, C)`` in float32.

    Raises:
        ValueError: If the weights do not cover the keypoints, the cameras and the strides, or
            the channels do not split into their groups.
        RuntimeError: If the features are on CUDA and the extension is not built.
    """
    num_views, num_levels = features.spatial_shapes.shape[:2]
    expected = (*sampling_locations.shape[:4], num_levels)
    if sampling_locations.shape[3] != num_views or tuple(weights.shape[:5]) != expected:
        raise ValueError(
            f"The weights must be (B, N, P, V, L, G) over the keypoints "
            f"{tuple(sampling_locations.shape)} in {num_views} cameras and {num_levels} "
            f"strides, got {tuple(weights.shape)}."
        )
    if features.features.shape[2] % weights.shape[5] != 0:
        raise ValueError(
            f"The {features.features.shape[2]} channels do not split into "
            f"{weights.shape[5]} groups."
        )
    device_type = features.features.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        arguments = (
            _contiguous(features.features, torch.float32),
            _contiguous(features.spatial_shapes, torch.int32),
            _contiguous(features.level_start_index, torch.int32),
            _contiguous(sampling_locations, torch.float32),
            _contiguous(weights, torch.float32),
        )
        if torch.onnx.is_in_onnx_export():
            return _ImageDeformableAggregationExport.apply(*arguments)
        if device_type != "cuda":
            return _aggregate_maps(*arguments)
        if image_deformable_aggregation_ext is None:
            raise RuntimeError(
                "The CUDA extension of the image deformable aggregation is not built, run "
                "`pixi run --environment dev setup-project`."
            )
        return _ImageDeformableAggregationCuda.apply(*arguments)
