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
// Adapted from projects/mmdet3d_plugin/ops/src/deformable_aggregation.cpp of
// https://github.com/HorizonRobotics/Sparse4D (MIT License).

#include <torch/torch.h>

#ifdef WITH_CUDA
// Implemented in image_deformable_aggregation_cuda.cu
at::Tensor image_deformable_aggregation_forward_cuda(
  const at::Tensor & features, const at::Tensor & spatial_shapes,
  const at::Tensor & level_start_index, const at::Tensor & sampling_locations,
  const at::Tensor & weights);

void image_deformable_aggregation_backward_cuda(
  const at::Tensor & features, const at::Tensor & spatial_shapes,
  const at::Tensor & level_start_index, const at::Tensor & sampling_locations,
  const at::Tensor & weights, const at::Tensor & grad_output, at::Tensor & grad_features,
  at::Tensor & grad_sampling_locations, at::Tensor & grad_weights);
#endif

namespace
{
/**
 * @brief Check the layout the kernels index the tensors with.
 *
 * @param features Flattened maps of every camera and stride, shape (B, F, C), float32.
 * @param spatial_shapes Height and width of every map, shape (V, L, 2), int32.
 * @param level_start_index First row of every map in ``features``, shape (V, L), int32.
 * @param sampling_locations Keypoints in every camera over the unit image, shape
 *   (B, N, P, V, 2), float32.
 * @param weights Weight of every sample per feature group, shape (B, N, P, V, L, G), float32.
 */
void check_inputs(
  const at::Tensor & features, const at::Tensor & spatial_shapes,
  const at::Tensor & level_start_index, const at::Tensor & sampling_locations,
  const at::Tensor & weights)
{
  TORCH_CHECK(features.dim() == 3, "features must have shape (B, F, C)");
  TORCH_CHECK(
    spatial_shapes.dim() == 3 && spatial_shapes.size(2) == 2,
    "spatial_shapes must have shape (V, L, 2)");
  TORCH_CHECK(
    level_start_index.dim() == 2 && level_start_index.size(0) == spatial_shapes.size(0) &&
      level_start_index.size(1) == spatial_shapes.size(1),
    "level_start_index must have shape (V, L)");
  TORCH_CHECK(
    sampling_locations.dim() == 5 && sampling_locations.size(4) == 2 &&
      sampling_locations.size(0) == features.size(0) &&
      sampling_locations.size(3) == spatial_shapes.size(0),
    "sampling_locations must have shape (B, N, P, V, 2)");
  TORCH_CHECK(
    weights.dim() == 6 && weights.size(0) == sampling_locations.size(0) &&
      weights.size(1) == sampling_locations.size(1) &&
      weights.size(2) == sampling_locations.size(2) &&
      weights.size(3) == sampling_locations.size(3) && weights.size(4) == spatial_shapes.size(1),
    "weights must have shape (B, N, P, V, L, G)");
  TORCH_CHECK(
    features.size(2) % weights.size(5) == 0, "the channels must split into the weight groups");
  TORCH_CHECK(features.scalar_type() == at::ScalarType::Float, "features must be float32");
  TORCH_CHECK(
    sampling_locations.scalar_type() == at::ScalarType::Float,
    "sampling_locations must be float32");
  TORCH_CHECK(weights.scalar_type() == at::ScalarType::Float, "weights must be float32");
  TORCH_CHECK(spatial_shapes.scalar_type() == at::ScalarType::Int, "spatial_shapes must be int32");
  TORCH_CHECK(
    level_start_index.scalar_type() == at::ScalarType::Int, "level_start_index must be int32");
  TORCH_CHECK(
    features.is_contiguous() && spatial_shapes.is_contiguous() &&
      level_start_index.is_contiguous() && sampling_locations.is_contiguous() &&
      weights.is_contiguous(),
    "all inputs must be contiguous");
  TORCH_CHECK(
    features.is_cuda() && spatial_shapes.is_cuda() && level_start_index.is_cuda() &&
      sampling_locations.is_cuda() && weights.is_cuda(),
    "the image deformable aggregation is only implemented for CUDA tensors");
}
}  // namespace

/**
 * @brief Aggregate the maps of every camera and stride at the keypoints of every anchor.
 *
 * Every keypoint a camera sees reads every stride of that camera bilinearly, and the samples
 * are summed with their weights per feature group.
 *
 * @param features Flattened maps of every camera and stride, shape (B, F, C), float32.
 * @param spatial_shapes Height and width of every map, shape (V, L, 2), int32.
 * @param level_start_index First row of every map in ``features``, shape (V, L), int32.
 * @param sampling_locations Keypoints in every camera over the unit image, shape
 *   (B, N, P, V, 2), float32. A camera samples the keypoints strictly inside (0, 1) alone.
 * @param weights Weight of every sample per feature group, shape (B, N, P, V, L, G), float32.
 * @return Aggregated features of shape (B, N, C), float32.
 */
at::Tensor image_deformable_aggregation_forward(
  const at::Tensor & features, const at::Tensor & spatial_shapes,
  const at::Tensor & level_start_index, const at::Tensor & sampling_locations,
  const at::Tensor & weights)
{
  check_inputs(features, spatial_shapes, level_start_index, sampling_locations, weights);
#ifdef WITH_CUDA
  return image_deformable_aggregation_forward_cuda(
    features, spatial_shapes, level_start_index, sampling_locations, weights);
#else
  TORCH_CHECK(false, "image_deformable_aggregation_forward was compiled without CUDA");
#endif
}

/**
 * @brief Accumulate the gradients of the aggregation into zero-initialized tensors.
 *
 * @param features Flattened maps of every camera and stride, shape (B, F, C), float32.
 * @param spatial_shapes Height and width of every map, shape (V, L, 2), int32.
 * @param level_start_index First row of every map in ``features``, shape (V, L), int32.
 * @param sampling_locations Keypoints in every camera over the unit image, shape
 *   (B, N, P, V, 2), float32.
 * @param weights Weight of every sample per feature group, shape (B, N, P, V, L, G), float32.
 * @param grad_output Gradient of the aggregated features, shape (B, N, C), float32.
 * @param grad_features Gradient of ``features``, written in place.
 * @param grad_sampling_locations Gradient of ``sampling_locations``, written in place.
 * @param grad_weights Gradient of ``weights``, written in place.
 */
void image_deformable_aggregation_backward(
  const at::Tensor & features, const at::Tensor & spatial_shapes,
  const at::Tensor & level_start_index, const at::Tensor & sampling_locations,
  const at::Tensor & weights, const at::Tensor & grad_output, at::Tensor & grad_features,
  at::Tensor & grad_sampling_locations, at::Tensor & grad_weights)
{
  check_inputs(features, spatial_shapes, level_start_index, sampling_locations, weights);
  TORCH_CHECK(
    grad_output.dim() == 3 && grad_output.size(0) == features.size(0) &&
      grad_output.size(1) == sampling_locations.size(1) && grad_output.size(2) == features.size(2),
    "grad_output must have shape (B, N, C)");
  TORCH_CHECK(
    grad_output.scalar_type() == at::ScalarType::Float && grad_output.is_contiguous() &&
      grad_output.is_cuda(),
    "grad_output must be a contiguous float32 CUDA tensor");
  TORCH_CHECK(
    grad_features.sizes() == features.sizes() &&
      grad_sampling_locations.sizes() == sampling_locations.sizes() &&
      grad_weights.sizes() == weights.sizes(),
    "the gradients must have the shapes of their inputs");
  TORCH_CHECK(
    grad_features.scalar_type() == at::ScalarType::Float &&
      grad_sampling_locations.scalar_type() == at::ScalarType::Float &&
      grad_weights.scalar_type() == at::ScalarType::Float && grad_features.is_contiguous() &&
      grad_sampling_locations.is_contiguous() && grad_weights.is_contiguous() &&
      grad_features.is_cuda() && grad_sampling_locations.is_cuda() && grad_weights.is_cuda(),
    "the gradients must be contiguous float32 CUDA tensors");
#ifdef WITH_CUDA
  image_deformable_aggregation_backward_cuda(
    features, spatial_shapes, level_start_index, sampling_locations, weights, grad_output,
    grad_features, grad_sampling_locations, grad_weights);
#else
  TORCH_CHECK(false, "image_deformable_aggregation_backward was compiled without CUDA");
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
  m.doc() = "Deformable aggregation of multi-camera multi-scale image features";
  m.def(
    "image_deformable_aggregation_forward", &image_deformable_aggregation_forward,
    "Aggregate image features at projected keypoints (CUDA)", py::arg("features"),
    py::arg("spatial_shapes"), py::arg("level_start_index"), py::arg("sampling_locations"),
    py::arg("weights"));
  m.def(
    "image_deformable_aggregation_backward", &image_deformable_aggregation_backward,
    "Gradients of the image deformable aggregation (CUDA)", py::arg("features"),
    py::arg("spatial_shapes"), py::arg("level_start_index"), py::arg("sampling_locations"),
    py::arg("weights"), py::arg("grad_output"), py::arg("grad_features"),
    py::arg("grad_sampling_locations"), py::arg("grad_weights"));
}
