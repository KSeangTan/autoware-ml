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

"""Tests for the image deformable aggregation operator."""

from __future__ import annotations

import io
import itertools
import math

import onnx
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from autoware_ml.ops.deformable_aggregation.image_deformable_aggregation import (
    OUTSIDE,
    FlatImageFeatures,
    ImageFeatures,
    image_deformable_aggregation,
    project_key_points,
    unit_image_locations,
)

IMAGE_SIZE = (2, 4)
# Turns the lidar frame half around its z axis
_FLIP = torch.tensor([-1.0, -1.0, 1.0, 1.0])


def _camera_along_x() -> torch.Tensor:
    """Camera at the origin looking along ``x``, one metre wide per pixel at one metre depth."""
    lidar2cam = torch.tensor(
        [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    intrinsics = torch.eye(4)
    intrinsics[0, 2] = IMAGE_SIZE[1] / 2.0 - 0.5
    intrinsics[1, 2] = IMAGE_SIZE[0] / 2.0 - 0.5
    return (intrinsics @ lidar2cam)[None, None]


def _row_major(height: int, width: int) -> torch.Tensor:
    """One camera map of one channel whose cells count up row by row from 1."""
    values = torch.arange(1.0, height * width + 1.0)
    return values.reshape(1, 1, 1, height, width)


def test_projection_places_the_optical_axis_at_the_middle_and_hides_what_is_behind() -> None:
    # On the axis, one pixel to the right and half a pixel down of it, behind the camera and
    # in front of it past the left border of the image
    key_points = torch.tensor(
        [[[[2.0, 0.0, 0.0], [2.0, -2.0, -1.0], [-2.0, 0.0, 0.0], [1.0, 5.0, 0.0]]]]
    )

    grid, visible = project_key_points(key_points, _camera_along_x(), IMAGE_SIZE)

    assert grid.shape == (1, 1, 1, 4, 2)
    assert visible[0, 0, 0].tolist() == [True, True, False, False]
    assert torch.allclose(grid[0, 0, 0, 0], torch.tensor([0.0, 0.0]))
    assert torch.allclose(grid[0, 0, 0, 1], torch.tensor([0.5, 0.5]))
    assert torch.all(grid[0, 0, 0, 2:] == OUTSIDE)


def _one_camera_features(feature_map: torch.Tensor) -> ImageFeatures:
    """Pyramid of one stride over the camera along ``x``."""
    return ImageFeatures(
        levels=(feature_map,), strides=(1,), lidar2image=_camera_along_x(), image_size=IMAGE_SIZE
    )


def _two_camera_features(generator: torch.Generator, channels: int = 4) -> ImageFeatures:
    """Random pyramid of two strides of a camera along ``x`` and one looking the other way."""
    fine = torch.randn((2, 2, channels, 2, 4), generator=generator)
    coarse = torch.randn((2, 2, channels, 1, 2), generator=generator)
    lidar2image = torch.cat([_camera_along_x(), _camera_along_x() @ torch.diag(_FLIP)], dim=1)
    return ImageFeatures(
        levels=(fine, coarse),
        strides=(1, 2),
        lidar2image=lidar2image.expand(2, -1, -1, -1),
        image_size=IMAGE_SIZE,
    )


def _key_points(generator: torch.Generator) -> torch.Tensor:
    """Keypoints of three anchors of two frames: two in front of the first camera, one behind."""
    key_points = torch.rand((2, 3, 5, 3), generator=generator) - 0.5
    key_points[..., 0] = torch.tensor([2.0, 3.0, -2.0])[:, None]
    return key_points


def _loop_reference(
    features: ImageFeatures, key_points: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Loop over the frames, anchors, keypoints, cameras, strides and cells as the kernel does."""
    batch_size, num_anchor, num_points, num_views, num_levels, num_groups = weights.shape
    channels = features.levels[0].shape[2]
    group_channels = channels // num_groups
    grid, visible = project_key_points(key_points, features.lidar2image, features.image_size)
    output = torch.zeros(batch_size, num_anchor, channels, dtype=torch.float64)
    indices = itertools.product(
        range(batch_size), range(num_anchor), range(num_points), range(num_views)
    )
    for batch, anchor, point, view in indices:
        if not visible[batch, view, anchor, point]:
            continue
        location = (grid[batch, view, anchor, point].double() + 1.0) * 0.5
        for level_index, level in enumerate(features.levels):
            height, width = level.shape[-2:]
            column = float(location[0]) * width - 0.5
            row = float(location[1]) * height - 0.5
            row_low, column_low = math.floor(row), math.floor(column)
            value = torch.zeros(channels, dtype=torch.float64)
            for row_step, column_step in itertools.product((0, 1), (0, 1)):
                cell_row, cell_column = row_low + row_step, column_low + column_step
                if not (0 <= cell_row < height and 0 <= cell_column < width):
                    continue
                row_weight = row - row_low if row_step else 1.0 - (row - row_low)
                column_weight = column - column_low if column_step else 1.0 - (column - column_low)
                cell = level[batch, view, :, cell_row, cell_column].double()
                value += row_weight * column_weight * cell
            group_weights = weights[batch, anchor, point, view, level_index].double()
            output[batch, anchor] += value * group_weights.repeat_interleave(group_channels)
    return output


def test_flattened_pyramid_lays_the_maps_out_camera_major_from_the_finest_stride() -> None:
    features = _two_camera_features(torch.Generator().manual_seed(0))

    flat = features.flattened

    fine, coarse = features.levels
    assert flat.features.shape == (2, 2 * (8 + 2), 4)
    assert flat.spatial_shapes.tolist() == [[[2, 4], [1, 2]]] * 2
    assert flat.level_start_index.tolist() == [[0, 8], [10, 18]]
    assert flat.spatial_shapes.dtype == flat.level_start_index.dtype == torch.int32
    # Row 1, column 2 of the fine map of the second camera, and the second cell of its coarse map
    assert torch.equal(flat.features[1, 10 + 1 * 4 + 2], fine[1, 1, :, 1, 2])
    assert torch.equal(flat.features[1, 18 + 1], coarse[1, 1, :, 0, 1])
    assert features.flattened is flat


def test_aggregation_reads_a_pixel_at_its_center_and_nothing_where_the_camera_does_not_see() -> (
    None
):
    features = _one_camera_features(_row_major(*IMAGE_SIZE))
    # The pixel centers of the top row sit 1.5 and 0.5 pixels left of the axis and half up,
    # the last keypoint is behind the camera. One anchor per keypoint.
    key_points = torch.tensor(
        [[[[1.0, 1.5, 0.5]], [[1.0, 0.5, 0.5]], [[1.0, -1.5, -0.5]], [[-1.0, 0.0, 0.0]]]]
    )
    grid, _ = project_key_points(key_points, features.lidar2image, IMAGE_SIZE)

    aggregated = image_deformable_aggregation(
        features.flattened, unit_image_locations(grid), torch.ones(1, 4, 1, 1, 1, 1)
    )

    assert aggregated.shape == (1, 4, 1)
    assert torch.allclose(aggregated.flatten(), torch.tensor([1.0, 2.0, 8.0, 0.0]))


def test_aggregation_sums_the_cameras_and_strides_per_feature_group() -> None:
    generator = torch.Generator().manual_seed(0)
    features = _two_camera_features(generator)
    key_points = _key_points(generator)
    weights = torch.rand((2, 3, 5, 2, 2, 2), generator=generator)
    grid, visible = project_key_points(key_points, features.lidar2image, IMAGE_SIZE)

    aggregated = image_deformable_aggregation(
        features.flattened, unit_image_locations(grid), weights
    )

    expected = _loop_reference(features, key_points, weights)
    assert torch.allclose(aggregated.double(), expected, atol=1e-5)
    # Each camera sees the anchors in front of it alone
    assert visible.any(dim=-1)[0].tolist() == [[True, True, False], [False, False, True]]


def test_aggregation_checks_the_weights_against_the_cameras_and_the_groups() -> None:
    generator = torch.Generator().manual_seed(0)
    features = _two_camera_features(generator)
    grid, _ = project_key_points(_key_points(generator), features.lidar2image, IMAGE_SIZE)
    locations = unit_image_locations(grid)

    with pytest.raises(ValueError, match="2 cameras and 2 strides"):
        image_deformable_aggregation(features.flattened, locations, torch.ones(2, 3, 5, 2, 1, 2))
    with pytest.raises(ValueError, match="do not split into 3 groups"):
        image_deformable_aggregation(features.flattened, locations, torch.ones(2, 3, 5, 2, 2, 3))


@pytest.fixture
def cuda_device() -> torch.device:
    """The CUDA device, the test is skipped on a machine without one."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda")


def test_cuda_kernel_matches_the_loop_and_the_gradients_of_the_cpu_aggregation(
    cuda_device: torch.device,
) -> None:
    generator = torch.Generator().manual_seed(0)
    features = _two_camera_features(generator, channels=8)
    key_points = _key_points(generator)
    weights = torch.rand((2, 3, 5, 2, 2, 4), generator=generator)
    grid, _ = project_key_points(key_points, features.lidar2image, IMAGE_SIZE)
    flat = features.flattened

    def aggregate(device: torch.device) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Aggregate on a device, with the gradients of a weighted sum of the output."""
        inputs = [
            tensor.clone().to(device).requires_grad_(True)
            for tensor in (flat.features, unit_image_locations(grid), weights)
        ]
        placed = FlatImageFeatures(
            inputs[0], flat.spatial_shapes.to(device), flat.level_start_index.to(device)
        )
        output = image_deformable_aggregation(placed, inputs[1], inputs[2])
        scale = torch.linspace(0.5, 1.5, output.numel(), device=device).reshape(output.shape)
        gradients = torch.autograd.grad((output * scale).sum(), inputs)
        return output.detach().cpu(), tuple(gradient.cpu() for gradient in gradients)

    cpu_output, cpu_gradients = aggregate(torch.device("cpu"))
    cuda_output, cuda_gradients = aggregate(cuda_device)

    assert torch.allclose(
        cuda_output.double(), _loop_reference(features, key_points, weights), atol=1e-5
    )
    assert torch.allclose(cuda_output, cpu_output, atol=1e-5)
    for cuda_gradient, cpu_gradient in zip(cuda_gradients, cpu_gradients, strict=True):
        assert cuda_gradient.abs().sum() > 0
        assert torch.allclose(cuda_gradient, cpu_gradient, atol=1e-4)


def test_cuda_kernel_computes_in_float32_under_autocast(cuda_device: torch.device) -> None:
    generator = torch.Generator().manual_seed(0)
    features = _two_camera_features(generator)
    grid, _ = project_key_points(_key_points(generator), features.lidar2image, IMAGE_SIZE)
    flat = features.flattened
    placed = FlatImageFeatures(
        flat.features.to(cuda_device),
        flat.spatial_shapes.to(cuda_device),
        flat.level_start_index.to(cuda_device),
    )
    locations = unit_image_locations(grid).to(cuda_device)
    weights = torch.rand((2, 3, 5, 2, 2, 2), generator=generator).to(cuda_device)

    expected = image_deformable_aggregation(placed, locations, weights)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        aggregated = image_deformable_aggregation(placed, locations, weights.bfloat16())

    assert aggregated.dtype == torch.float32
    assert torch.allclose(aggregated, expected, atol=2e-2)


# The scene of the comparison with grid_sample: cameras in a ring around the origin, over maps
# that are not square so a swap of rows and columns shows
RING_IMAGE_SIZE = (24, 40)
RING_STRIDES = (2, 4, 8)
RING_CHANNELS = 12
RING_GROUPS = 4
RING_FOCAL_LENGTH = 20.0


@pytest.fixture(params=["cpu", "cuda"])
def device(request: pytest.FixtureRequest) -> torch.device:
    """The CPU, where the aggregation samples per map, and CUDA, where its kernel runs."""
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device(request.param)


def _ring_features(
    generator: torch.Generator, device: torch.device, batch_size: int = 2, num_views: int = 3
) -> ImageFeatures:
    """Random pyramid of cameras at the origin looking outwards at even yaws."""
    height, width = RING_IMAGE_SIZE
    intrinsics = torch.eye(4)
    intrinsics[0, 0] = intrinsics[1, 1] = RING_FOCAL_LENGTH
    intrinsics[0, 2] = width / 2.0 - 0.5
    intrinsics[1, 2] = height / 2.0 - 0.5
    projections = []
    for view in range(num_views):
        yaw = 2.0 * math.pi * view / num_views
        cos, sin = math.cos(yaw), math.sin(yaw)
        # The optical axis along (cos, sin, 0), the image x to its right and the image y down
        lidar2cam = torch.eye(4)
        lidar2cam[:3, :3] = torch.tensor([[sin, -cos, 0.0], [0.0, 0.0, -1.0], [cos, sin, 0.0]])
        projections.append(intrinsics @ lidar2cam)
    levels = tuple(
        torch.randn(
            (batch_size, num_views, RING_CHANNELS, height // stride, width // stride),
            generator=generator,
        )
        .to(device)
        .requires_grad_(True)
        for stride in RING_STRIDES
    )
    return ImageFeatures(
        levels=levels,
        strides=RING_STRIDES,
        lidar2image=torch.stack(projections)[None].expand(batch_size, -1, -1, -1).to(device),
        image_size=RING_IMAGE_SIZE,
    )


def _ring_key_points(
    generator: torch.Generator, device: torch.device, batch_size: int = 2
) -> torch.Tensor:
    """Keypoints of anchors all around the cameras, so every camera sees some and misses most."""
    key_points = torch.rand((batch_size, 40, 7, 3), generator=generator) - 0.5
    return (key_points * torch.tensor([30.0, 30.0, 6.0])).to(device).requires_grad_(True)


def _ring_weights(
    generator: torch.Generator, device: torch.device, key_points: torch.Tensor, num_views: int = 3
) -> torch.Tensor:
    """Random weights ``(B, N, P, V, L, G)`` over the samples of the ring scene."""
    shape = (*key_points.shape[:3], num_views, len(RING_STRIDES), RING_GROUPS)
    return torch.rand(shape, generator=generator).to(device).requires_grad_(True)


def _grid_sample_aggregation(
    features: ImageFeatures, grid: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Aggregate with one ``F.grid_sample`` on the map of every camera and stride.

    Reads the pyramid as the camera branch returns it, not its flattened rows, so it also
    checks the layout the aggregation flattens the maps into.

    Args:
        features: Pyramid of the cameras.
        grid: Keypoints in every camera ``(B, V, N, P, 2)`` in ``[-1, 1]`` over the image.
        weights: Sampling weights ``(B, N, P, V, L, G)``.

    Returns:
        Aggregated features ``(B, N, C)``.
    """
    batch_size, num_anchor, num_points, num_views, _, num_groups = weights.shape
    channels = features.levels[0].shape[2]
    output = torch.zeros(
        (batch_size, num_anchor, num_groups, channels // num_groups), device=weights.device
    )
    for view in range(num_views):
        for level_index, level in enumerate(features.levels):
            sampled = F.grid_sample(
                level[:, view],
                grid[:, view],
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            # (B, C, N, P) to (B, N, P, G, C / G)
            sampled = sampled.permute(0, 2, 3, 1).reshape(
                batch_size, num_anchor, num_points, num_groups, channels // num_groups
            )
            output = output + (sampled * weights[:, :, :, view, level_index, :, None]).sum(dim=2)
    return output.reshape(batch_size, num_anchor, channels)


def test_aggregation_matches_grid_sample_on_every_camera_and_stride(
    device: torch.device,
) -> None:
    generator = torch.Generator().manual_seed(0)
    features = _ring_features(generator, device)
    key_points = _ring_key_points(generator, device)
    weights = _ring_weights(generator, device, key_points)
    grid, visible = project_key_points(key_points, features.lidar2image, RING_IMAGE_SIZE)

    with torch.no_grad():
        aggregated = image_deformable_aggregation(
            features.flattened, unit_image_locations(grid), weights
        )
        expected = _grid_sample_aggregation(features, grid, weights)

    assert aggregated.shape == expected.shape == (2, 40, RING_CHANNELS)
    assert torch.allclose(aggregated, expected, atol=1e-5)
    # The comparison covers the samples a camera sees and the ones it does not
    seen = visible.float().mean().item()
    assert 0.05 < seen < 0.95
    assert aggregated.abs().sum() > 0


def test_aggregation_gives_the_gradients_of_grid_sample(device: torch.device) -> None:
    generator = torch.Generator().manual_seed(0)
    features = _ring_features(generator, device)
    key_points = _ring_key_points(generator, device)
    weights = _ring_weights(generator, device, key_points)
    inputs = (*features.levels, key_points, weights)
    # A different factor on every output, so a gradient does not cancel over the channels
    scale = torch.linspace(0.5, 1.5, 2 * 40 * RING_CHANNELS, device=device).reshape(2, 40, -1)

    def gradients(aggregate_grid_sample: bool) -> tuple[torch.Tensor, ...]:
        grid, _ = project_key_points(key_points, features.lidar2image, RING_IMAGE_SIZE)
        if aggregate_grid_sample:
            output = _grid_sample_aggregation(features, grid, weights)
        else:
            output = image_deformable_aggregation(
                features.flattened, unit_image_locations(grid), weights
            )
        return torch.autograd.grad((output * scale).sum(), inputs)

    names = [*(f"level of stride {stride}" for stride in RING_STRIDES), "key_points", "weights"]
    for name, gradient, expected in zip(names, gradients(False), gradients(True), strict=True):
        assert expected.abs().sum() > 0, name
        tolerance = 1e-4 * float(expected.abs().max())
        assert torch.allclose(gradient, expected, atol=tolerance), name


def test_aggregation_matches_grid_sample_at_the_border_of_the_image(
    device: torch.device,
) -> None:
    generator = torch.Generator().manual_seed(0)
    features = _ring_features(generator, device, batch_size=1, num_views=1)
    height, width = RING_IMAGE_SIZE
    # Pixels of the first camera, which looks along x: within half a cell of the coarsest map
    # of every border, where a sample reads zeros past the map, in the corners, and just past
    # the image, where the camera does not see the keypoint
    pixels = torch.tensor(
        [
            [-0.4, 11.0],
            [39.4, 11.0],
            [20.0, -0.4],
            [20.0, 23.4],
            [-0.45, -0.45],
            [39.45, 23.45],
            [1.5, 22.0],
            [37.0, 1.5],
            [-0.6, 11.0],
            [39.6, 11.0],
            [20.0, -0.6],
            [20.0, 23.6],
        ]
    )
    depth = 5.0
    # Invert the projection of the camera along x at that depth
    lateral = -(pixels[:, 0] - (width / 2.0 - 0.5)) * depth / RING_FOCAL_LENGTH
    vertical = -(pixels[:, 1] - (height / 2.0 - 0.5)) * depth / RING_FOCAL_LENGTH
    key_points = torch.stack([torch.full_like(lateral, depth), lateral, vertical], dim=-1)
    # One anchor per keypoint
    key_points = key_points[None, :, None].to(device)
    weights = _ring_weights(generator, device, key_points, num_views=1)
    grid, visible = project_key_points(key_points, features.lidar2image, RING_IMAGE_SIZE)

    with torch.no_grad():
        aggregated = image_deformable_aggregation(
            features.flattened, unit_image_locations(grid), weights
        )
        expected = _grid_sample_aggregation(features, grid, weights)

    assert visible.flatten().tolist() == [True] * 8 + [False] * 4
    assert torch.allclose(aggregated, expected, atol=1e-5)
    assert (aggregated[0, :8].abs().sum(dim=-1) > 0).all()
    assert torch.all(aggregated[0, 8:] == 0)


def test_aggregation_matches_grid_sample_with_keypoints_of_every_camera(
    device: torch.device,
) -> None:
    generator = torch.Generator().manual_seed(0)
    features = _ring_features(generator, device)
    key_points = _ring_key_points(generator, device).detach()
    weights = _ring_weights(generator, device, key_points).detach()
    # Every camera samples the anchors somewhere else, as with the time offset of its image
    shifts = (torch.rand((2, 3, 40, 1, 3), generator=generator) - 0.5).to(device) * 2.0
    grid, _ = project_key_points(
        key_points[:, None] + shifts, features.lidar2image, RING_IMAGE_SIZE
    )
    unshifted_grid, _ = project_key_points(key_points, features.lidar2image, RING_IMAGE_SIZE)

    with torch.no_grad():
        aggregated = image_deformable_aggregation(
            features.flattened, unit_image_locations(grid), weights
        )
        expected = _grid_sample_aggregation(features, grid, weights)
        unshifted = _grid_sample_aggregation(features, unshifted_grid, weights)

    assert torch.allclose(aggregated, expected, atol=1e-5)
    assert not torch.allclose(aggregated, unshifted, atol=1e-3)


def test_aggregation_matches_grid_sample_under_autocast(cuda_device: torch.device) -> None:
    generator = torch.Generator().manual_seed(0)
    features = _ring_features(generator, cuda_device)
    key_points = _ring_key_points(generator, cuda_device).detach()
    weights = _ring_weights(generator, cuda_device, key_points).detach()
    grid, _ = project_key_points(key_points, features.lidar2image, RING_IMAGE_SIZE)
    half_features = ImageFeatures(
        levels=tuple(level.detach().bfloat16() for level in features.levels),
        strides=RING_STRIDES,
        lidar2image=features.lidar2image,
        image_size=RING_IMAGE_SIZE,
    )

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        aggregated = image_deformable_aggregation(
            half_features.flattened, unit_image_locations(grid), weights
        )
    with torch.no_grad():
        # The same rounded features in float32, the aggregation itself does not round
        rounded = ImageFeatures(
            levels=tuple(level.float() for level in half_features.levels),
            strides=RING_STRIDES,
            lidar2image=features.lidar2image,
            image_size=RING_IMAGE_SIZE,
        )
        expected = _grid_sample_aggregation(rounded, grid, weights)

    assert aggregated.dtype == torch.float32
    assert torch.allclose(aggregated, expected, atol=1e-5)


class _Aggregation(nn.Module):
    """The aggregation over a pyramid of constant shapes, as a head traces it."""

    def __init__(self, features: FlatImageFeatures) -> None:
        super().__init__()
        self.register_buffer("spatial_shapes", features.spatial_shapes)
        self.register_buffer("level_start_index", features.level_start_index)

    def forward(
        self, features: torch.Tensor, locations: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        flat = FlatImageFeatures(features, self.spatial_shapes, self.level_start_index)
        return image_deformable_aggregation(flat, locations, weights)


def test_export_emits_one_aggregation_node_with_the_inputs_of_the_kernel() -> None:
    generator = torch.Generator().manual_seed(0)
    features = _two_camera_features(generator)
    grid, _ = project_key_points(_key_points(generator), features.lidar2image, IMAGE_SIZE)
    flat = features.flattened
    weights = torch.rand((2, 3, 5, 2, 2, 2), generator=generator)

    buffer = io.BytesIO()
    torch.onnx.export(
        _Aggregation(flat),
        (flat.features, unit_image_locations(grid), weights),
        buffer,
        input_names=["features", "sampling_locations", "weights"],
        output_names=["aggregated"],
        opset_version=17,
        dynamo=False,
        custom_opsets={"autoware": 1},
    )

    graph = onnx.load_from_string(buffer.getvalue()).graph
    nodes = [node for node in graph.node if node.op_type == "ImageDeformableAggregation"]
    assert len(nodes) == 1 and nodes[0].domain == "autoware"
    assert len(nodes[0].input) == 5
    assert [nodes[0].input[index] for index in (0, 3, 4)] == [
        "features",
        "sampling_locations",
        "weights",
    ]
    output_shape = [dim.dim_value for dim in graph.output[0].type.tensor_type.shape.dim]
    assert output_shape == [2, 3, 4]


def test_normalized_projection_does_not_change_with_the_image_resolution() -> None:
    small = ImageFeatures(
        levels=(torch.zeros(1, 1, 1, 2, 4),),
        strides=(1,),
        lidar2image=_camera_along_x(),
        image_size=IMAGE_SIZE,
    )
    doubling = torch.diag(torch.tensor([2.0, 2.0, 1.0, 1.0]))
    large = ImageFeatures(
        levels=(torch.zeros(1, 1, 1, 4, 8),),
        strides=(1,),
        lidar2image=doubling @ _camera_along_x(),
        image_size=(4, 8),
    )

    assert small.normalized_projection().shape == (1, 1, 3, 4)
    assert torch.allclose(small.normalized_projection(), large.normalized_projection())


@pytest.mark.parametrize(
    ("levels", "strides", "match"),
    [
        ((), (), "one level per stride"),
        ((torch.zeros(1, 1, 1, 2, 4),), (1, 2), "one level per stride"),
        ((torch.zeros(1, 1, 1, 1, 2), torch.zeros(1, 1, 1, 2, 4)), (2, 1), "rise from the finest"),
        ((torch.zeros(1, 1, 1, 2, 4),), (2,), "must be 1x2"),
        ((torch.zeros(1, 3, 1, 2, 4),), (1,), "cameras of lidar2image"),
    ],
)
def test_image_features_check_the_pyramid_against_its_strides(
    levels: tuple[torch.Tensor, ...], strides: tuple[int, ...], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ImageFeatures(
            levels=levels, strides=strides, lidar2image=_camera_along_x(), image_size=IMAGE_SIZE
        )
