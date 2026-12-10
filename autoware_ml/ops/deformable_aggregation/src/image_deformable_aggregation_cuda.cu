// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Adapted from projects/mmdet3d_plugin/ops/src/deformable_aggregation_cuda.cu of
// https://github.com/HorizonRobotics/Sparse4D (MIT License).
//
// Differences from Sparse4D: the sample index and the feature offsets are 64 bit, so a batch
// of many anchors and cameras does not overflow them, the bilinear interpolation of the two
// kernels is one function, and the launch runs on the current stream of PyTorch.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include <cstdint>

/**
 * @file image_deformable_aggregation_cuda.cu
 * @brief CUDA kernels of the deformable aggregation over the camera pyramids.
 *
 * The maps of every camera and stride are flattened into the rows of one tensor. One thread
 * handles one channel of one sample, a keypoint of an anchor in one stride of one camera: it
 * reads the four cells around the keypoint and adds their interpolation, times the weight of
 * the feature group of the channel, to the output of the anchor. Nothing is stored per sample,
 * so the memory is that of the inputs and of the output.
 */

namespace
{
/// Number of threads per CUDA block; one thread handles one channel of one sample.
constexpr int kThreadsPerBlock = 256;

/// Sizes of the tensors the kernels index.
struct Layout
{
  int64_t batch_size;
  int64_t num_features;
  int64_t num_channels;
  int64_t num_cameras;
  int64_t num_levels;
  int64_t num_anchors;
  int64_t num_points;
  int64_t num_groups;
};

/// One channel of one sample: where it reads, and where its weight and its output are.
struct Sample
{
  /// Whether the camera sees the keypoint
  bool visible;
  /// Offset of the weight of the feature group of the channel
  int64_t weight_offset;
  /// Offset of the x of the keypoint in the sampling locations, its y follows
  int64_t location_offset;
  /// Offset of the channel of the anchor in the output
  int64_t output_offset;
  /// Offset of the channel of the first cell of the map in the features
  int64_t feature_offset;
  /// Height and width of the map
  int height;
  int width;
  /// Keypoint in cells of the map, the center of the first cell at 0
  float row;
  float column;
};

/// The four cells around a keypoint with their interpolation weights.
struct Bilinear
{
  /// Offset of the channel of every cell in the features, -1 for a cell outside the map
  int64_t offsets[4];
  /// Interpolation weight of every cell
  float weights[4];
  /// Fraction of the keypoint between the low and the high rows and columns
  float row_fraction;
  float column_fraction;
};

/**
 * @brief Decode the index of a thread into the sample it handles.
 *
 * The index runs over (batch, anchor, point, camera, level, channel), the order of the
 * weights followed by the channels of a feature group.
 */
__device__ Sample decode_sample(
  int64_t index, const Layout & layout, const int * spatial_shapes, const int * level_start_index,
  const float * sampling_locations)
{
  Sample sample;
  sample.weight_offset = index / (layout.num_channels / layout.num_groups);
  const int64_t channel = index % layout.num_channels;
  index /= layout.num_channels;
  const int64_t level = index % layout.num_levels;
  index /= layout.num_levels;
  const int64_t camera = index % layout.num_cameras;
  index /= layout.num_cameras;
  const int64_t point = index % layout.num_points;
  index /= layout.num_points;
  // The anchor of the batch, index is now batch * num_anchors + anchor
  const int64_t anchor = index;
  const int64_t batch = index / layout.num_anchors;

  sample.location_offset = ((anchor * layout.num_points + point) * layout.num_cameras + camera) * 2;
  sample.output_offset = anchor * layout.num_channels + channel;
  const float location_x = sampling_locations[sample.location_offset];
  const float location_y = sampling_locations[sample.location_offset + 1];
  sample.visible = location_x > 0.0f && location_x < 1.0f && location_y > 0.0f && location_y < 1.0f;
  if (!sample.visible) {
    return sample;
  }
  const int64_t map = camera * layout.num_levels + level;
  sample.feature_offset =
    (batch * layout.num_features + level_start_index[map]) * layout.num_channels + channel;
  sample.height = spatial_shapes[map * 2];
  sample.width = spatial_shapes[map * 2 + 1];
  // The center of a cell sits half a cell in, as grid_sample places it with align_corners off
  sample.row = location_y * sample.height - 0.5f;
  sample.column = location_x * sample.width - 0.5f;
  return sample;
}

/// Find the four cells around the keypoint of a sample, a cell outside the map reads zero.
__device__ Bilinear bilinear_cells(const Sample & sample, const Layout & layout)
{
  const int row_low = static_cast<int>(floorf(sample.row));
  const int column_low = static_cast<int>(floorf(sample.column));
  const int row_high = row_low + 1;
  const int column_high = column_low + 1;

  Bilinear cells;
  cells.row_fraction = sample.row - row_low;
  cells.column_fraction = sample.column - column_low;
  const float row_rest = 1.0f - cells.row_fraction;
  const float column_rest = 1.0f - cells.column_fraction;
  cells.weights[0] = row_rest * column_rest;
  cells.weights[1] = row_rest * cells.column_fraction;
  cells.weights[2] = cells.row_fraction * column_rest;
  cells.weights[3] = cells.row_fraction * cells.column_fraction;

  const bool row_low_inside = row_low >= 0;
  const bool row_high_inside = row_high <= sample.height - 1;
  const bool column_low_inside = column_low >= 0;
  const bool column_high_inside = column_high <= sample.width - 1;
  const int64_t row_stride = static_cast<int64_t>(sample.width) * layout.num_channels;
  const int64_t low_row = sample.feature_offset + row_low * row_stride;
  const int64_t high_row = low_row + row_stride;
  const int64_t low_column = column_low * layout.num_channels;
  const int64_t high_column = low_column + layout.num_channels;
  cells.offsets[0] = row_low_inside && column_low_inside ? low_row + low_column : -1;
  cells.offsets[1] = row_low_inside && column_high_inside ? low_row + high_column : -1;
  cells.offsets[2] = row_high_inside && column_low_inside ? high_row + low_column : -1;
  cells.offsets[3] = row_high_inside && column_high_inside ? high_row + high_column : -1;
  return cells;
}

__global__ void image_deformable_aggregation_kernel(
  const int64_t num_kernels, const Layout layout, const float * features,
  const int * spatial_shapes, const int * level_start_index, const float * sampling_locations,
  const float * weights, float * output)
{
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= num_kernels) {
    return;
  }
  const Sample sample =
    decode_sample(index, layout, spatial_shapes, level_start_index, sampling_locations);
  if (!sample.visible) {
    return;
  }
  const Bilinear cells = bilinear_cells(sample, layout);
  float value = 0.0f;
  for (int corner = 0; corner < 4; ++corner) {
    if (cells.offsets[corner] >= 0) {
      value += cells.weights[corner] * features[cells.offsets[corner]];
    }
  }
  atomicAdd(output + sample.output_offset, value * weights[sample.weight_offset]);
}

__global__ void image_deformable_aggregation_grad_kernel(
  const int64_t num_kernels, const Layout layout, const float * features,
  const int * spatial_shapes, const int * level_start_index, const float * sampling_locations,
  const float * weights, const float * grad_output, float * grad_features,
  float * grad_sampling_locations, float * grad_weights)
{
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= num_kernels) {
    return;
  }
  const Sample sample =
    decode_sample(index, layout, spatial_shapes, level_start_index, sampling_locations);
  if (!sample.visible) {
    return;
  }
  const Bilinear cells = bilinear_cells(sample, layout);
  const float grad = grad_output[sample.output_offset];
  const float grad_value = grad * weights[sample.weight_offset];

  // Derivative of every interpolation weight by the row and by the column of the keypoint
  const float row_rest = 1.0f - cells.row_fraction;
  const float column_rest = 1.0f - cells.column_fraction;
  const float by_row[4] = {
    -column_rest, -cells.column_fraction, column_rest, cells.column_fraction};
  const float by_column[4] = {-row_rest, row_rest, -cells.row_fraction, cells.row_fraction};

  float value = 0.0f;
  float grad_row = 0.0f;
  float grad_column = 0.0f;
  for (int corner = 0; corner < 4; ++corner) {
    if (cells.offsets[corner] < 0) {
      continue;
    }
    const float cell = features[cells.offsets[corner]];
    value += cells.weights[corner] * cell;
    grad_row += by_row[corner] * cell;
    grad_column += by_column[corner] * cell;
    atomicAdd(grad_features + cells.offsets[corner], cells.weights[corner] * grad_value);
  }
  atomicAdd(grad_weights + sample.weight_offset, grad * value);
  // The locations are over the unit image, a unit of them spans the cells of the map
  atomicAdd(
    grad_sampling_locations + sample.location_offset, sample.width * grad_column * grad_value);
  atomicAdd(
    grad_sampling_locations + sample.location_offset + 1, sample.height * grad_row * grad_value);
}

Layout make_layout(
  const at::Tensor & features, const at::Tensor & spatial_shapes,
  const at::Tensor & sampling_locations, const at::Tensor & weights)
{
  Layout layout;
  layout.batch_size = features.size(0);
  layout.num_features = features.size(1);
  layout.num_channels = features.size(2);
  layout.num_cameras = spatial_shapes.size(0);
  layout.num_levels = spatial_shapes.size(1);
  layout.num_anchors = sampling_locations.size(1);
  layout.num_points = sampling_locations.size(2);
  layout.num_groups = weights.size(5);
  return layout;
}

int64_t count_kernels(const Layout & layout)
{
  return layout.batch_size * layout.num_anchors * layout.num_points * layout.num_cameras *
         layout.num_levels * layout.num_channels;
}
}  // namespace

at::Tensor image_deformable_aggregation_forward_cuda(
  const at::Tensor & features, const at::Tensor & spatial_shapes,
  const at::Tensor & level_start_index, const at::Tensor & sampling_locations,
  const at::Tensor & weights)
{
  const at::cuda::OptionalCUDAGuard device_guard(device_of(features));
  const Layout layout = make_layout(features, spatial_shapes, sampling_locations, weights);
  at::Tensor output =
    at::zeros({layout.batch_size, layout.num_anchors, layout.num_channels}, features.options());
  const int64_t num_kernels = count_kernels(layout);
  if (num_kernels == 0) {
    return output;
  }
  const int64_t num_blocks = (num_kernels + kThreadsPerBlock - 1) / kThreadsPerBlock;
  TORCH_CHECK(num_blocks <= INT32_MAX, "too many samples for one launch of the aggregation");
  image_deformable_aggregation_kernel<<<
    static_cast<unsigned int>(num_blocks), kThreadsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
    num_kernels, layout, features.data_ptr<float>(), spatial_shapes.data_ptr<int>(),
    level_start_index.data_ptr<int>(), sampling_locations.data_ptr<float>(),
    weights.data_ptr<float>(), output.data_ptr<float>());
  AT_CUDA_CHECK(cudaGetLastError());
  return output;
}

void image_deformable_aggregation_backward_cuda(
  const at::Tensor & features, const at::Tensor & spatial_shapes,
  const at::Tensor & level_start_index, const at::Tensor & sampling_locations,
  const at::Tensor & weights, const at::Tensor & grad_output, at::Tensor & grad_features,
  at::Tensor & grad_sampling_locations, at::Tensor & grad_weights)
{
  const at::cuda::OptionalCUDAGuard device_guard(device_of(features));
  const Layout layout = make_layout(features, spatial_shapes, sampling_locations, weights);
  const int64_t num_kernels = count_kernels(layout);
  if (num_kernels == 0) {
    return;
  }
  const int64_t num_blocks = (num_kernels + kThreadsPerBlock - 1) / kThreadsPerBlock;
  TORCH_CHECK(num_blocks <= INT32_MAX, "too many samples for one launch of the aggregation");
  image_deformable_aggregation_grad_kernel<<<
    static_cast<unsigned int>(num_blocks), kThreadsPerBlock, 0, at::cuda::getCurrentCUDAStream()>>>(
    num_kernels, layout, features.data_ptr<float>(), spatial_shapes.data_ptr<int>(),
    level_start_index.data_ptr<int>(), sampling_locations.data_ptr<float>(),
    weights.data_ptr<float>(), grad_output.data_ptr<float>(), grad_features.data_ptr<float>(),
    grad_sampling_locations.data_ptr<float>(), grad_weights.data_ptr<float>());
  AT_CUDA_CHECK(cudaGetLastError());
}
