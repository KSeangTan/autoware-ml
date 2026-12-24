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

"""Unit tests for the multiview image encoder shared by the camera detectors."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
from jaxtyping import Float32

from autoware_ml.models.common import activation_checkpointing, multiview_image_encoder
from autoware_ml.models.common.multiview_image_encoder import MultiviewImageEncoder


_Images = Float32[torch.Tensor, "num_images 3 height width"]
_FeatureMap = Float32[torch.Tensor, "num_images channels feature_height feature_width"]


class _TwoScaleBackbone(nn.Module):
    """Stride-4 and stride-8 feature maps, as a tuple like the real multi-scale backbones."""

    def __init__(self) -> None:
        super().__init__()
        self.stage1 = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.stage2 = nn.Conv2d(8, 16, kernel_size=2, stride=2)

    def forward(self, images: _Images) -> tuple[_FeatureMap, _FeatureMap]:
        """Encode the images at two strides.

        Args:
            images: Camera images, the cameras folded into the batch.

        Returns:
            The 8-channel stride-4 map and the 16-channel stride-8 map.
        """
        stride4 = self.stage1(images)
        return stride4, self.stage2(stride4)


class _ProjectionNeck(nn.Module):
    """Projects every map to 4 channels; the first output is the primary feature."""

    def __init__(self) -> None:
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv2d(8, 4, 1), nn.Conv2d(16, 4, 1)])

    def forward(self, features: tuple[_FeatureMap, ...]) -> tuple[_FeatureMap, ...]:
        """Project every backbone map to 4 channels.

        Args:
            features: The stride-4 and stride-8 backbone maps.

        Returns:
            The two maps with 4 channels each, in the same order.
        """
        return tuple(project(feature) for project, feature in zip(self.projections, features))


class _FirstMapNeck(nn.Module):
    """Returns the first backbone map as a bare tensor."""

    def forward(self, features: tuple[_FeatureMap, ...]) -> _FeatureMap:
        """Return the first backbone map.

        Args:
            features: The backbone maps.

        Returns:
            The first map, not wrapped in a tuple.
        """
        return features[0]


class _TupleNeck(nn.Module):
    """Returns the backbone maps as a tuple."""

    def forward(self, features: tuple[_FeatureMap, ...]) -> tuple[_FeatureMap, ...]:
        """Return the backbone maps unchanged.

        Args:
            features: The backbone maps.

        Returns:
            The same maps as a tuple.
        """
        return tuple(features)


class _NormedTwoScaleBackbone(nn.Module):
    """The two-scale backbone with a batch normalization after every stage."""

    def __init__(self) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(nn.Conv2d(3, 8, kernel_size=4, stride=4), nn.BatchNorm2d(8))
        self.stage2 = nn.Sequential(nn.Conv2d(8, 16, kernel_size=2, stride=2), nn.BatchNorm2d(16))

    def forward(self, images: _Images) -> tuple[_FeatureMap, _FeatureMap]:
        """Encode the images at two strides.

        Args:
            images: Camera images, the cameras folded into the batch.

        Returns:
            The 8-channel stride-4 map and the 16-channel stride-8 map.
        """
        stride4 = self.stage1(images)
        return stride4, self.stage2(stride4)


def _build_encoder_pair() -> tuple[MultiviewImageEncoder, MultiviewImageEncoder]:
    """Build a plain and a checkpointed encoder in training mode sharing the same weights."""
    torch.manual_seed(0)
    plain = MultiviewImageEncoder(
        _NormedTwoScaleBackbone(), _ProjectionNeck(), return_all_levels=True
    )
    checkpointed = MultiviewImageEncoder(
        _NormedTwoScaleBackbone(),
        _ProjectionNeck(),
        return_all_levels=True,
        activation_checkpointing=True,
    )
    checkpointed.load_state_dict(plain.state_dict())
    return plain.train(), checkpointed.train()


def _images() -> Float32[torch.Tensor, "batch_size num_cams 3 height width"]:
    """Build a fixed batch of two samples of three 32 x 48 camera images."""
    torch.manual_seed(1)
    return torch.randn(2, 3, 3, 32, 48)


def _loss(levels: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Reduce the levels to a scalar that depends on every element, each weighted apart."""
    return sum(
        (level * torch.linspace(0.5, 1.5, level.numel()).view_as(level)).sum() for level in levels
    )


class TestMultiviewImageEncoder(unittest.TestCase):
    """The per-camera features, their levels, the accepted output forms and the image layout."""

    def test_encodes_every_camera_and_keeps_the_first_neck_output(self) -> None:
        """Test that every camera is encoded on its own and keeps the first neck output.

        Input: two samples of three 32 x 48 camera images, a two-scale backbone and a neck that
        projects both maps to four channels.
        Expected: every camera is encoded on its own, and its slot holds the first neck output of
        exactly that image, the stride-4 primary feature.
        Check: the shape is ``(2, 3, 4, 8, 12)``, and slot ``(1, 2)`` equals the first neck output
        of that image encoded alone.
        """
        torch.manual_seed(0)
        encoder = MultiviewImageEncoder(_TwoScaleBackbone(), _ProjectionNeck())
        images = torch.randn(2, 3, 3, 32, 48)

        features = encoder(images)

        self.assertEqual(features.shape, (2, 3, 4, 8, 12))
        expected = encoder.img_neck(encoder.img_backbone(images[1, 2:3]))[0][0]
        torch.testing.assert_close(features[1, 2], expected)

    def test_return_all_levels_folds_every_neck_output_per_camera(self) -> None:
        """Test that ``return_all_levels`` folds every neck level back per camera.

        Input: the two-scale backbone and the projection neck on two samples of three 32 x 48
        images, with ``return_all_levels``.
        Expected: both neck levels come back per camera, the stride-4 and the stride-8 one, and
        every slot holds the levels of exactly that image.
        Check: two levels of shapes ``(2, 3, 4, 8, 12)`` and ``(2, 3, 4, 4, 6)``, and slot
        ``(1, 2)`` of the second level equals that image's second neck output.
        """
        torch.manual_seed(0)
        encoder = MultiviewImageEncoder(
            _TwoScaleBackbone(), _ProjectionNeck(), return_all_levels=True
        )
        images = torch.randn(2, 3, 3, 32, 48)

        levels = encoder(images)

        self.assertIsInstance(levels, tuple)
        self.assertEqual(len(levels), 2)
        self.assertEqual(levels[0].shape, (2, 3, 4, 8, 12))
        self.assertEqual(levels[1].shape, (2, 3, 4, 4, 6))
        expected = encoder.img_neck(encoder.img_backbone(images[1, 2:3]))[1][0]
        torch.testing.assert_close(levels[1][1, 2], expected)

    def test_a_single_tensor_from_the_backbone_or_the_neck_is_accepted(self) -> None:
        """Test that a backbone or a neck returning one tensor is accepted.

        Input: a bare convolution as the backbone, which returns one tensor, with a neck that
        returns the first map as a bare tensor and with one that returns the maps as a tuple.
        Expected: one tensor from the backbone reaches the neck as a one-map tuple, and a bare
        tensor from the neck is the primary feature itself and a one-level pyramid, so both
        forms give the same feature.
        Check: the shape, the equality of the two features, and one level with
        ``return_all_levels``.
        """
        torch.manual_seed(0)
        backbone = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        images = torch.randn(1, 2, 3, 16, 16)

        from_tensor = MultiviewImageEncoder(backbone, _FirstMapNeck())(images)
        from_tuple = MultiviewImageEncoder(backbone, _TupleNeck())(images)
        levels = MultiviewImageEncoder(backbone, _FirstMapNeck(), return_all_levels=True)(images)

        self.assertEqual(from_tensor.shape, (1, 2, 8, 4, 4))
        torch.testing.assert_close(from_tensor, from_tuple)
        self.assertEqual(len(levels), 1)
        torch.testing.assert_close(levels[0], from_tensor)

    def test_rejects_a_batch_without_the_camera_axis(self) -> None:
        """Test that an image batch without the camera axis is refused.

        Input: a ``(B, C, H, W)`` image batch without the camera axis.
        Expected: the encoder folds the cameras into the batch and back, so it needs the
        ``(B, N, C, H, W)`` layout and refuses another one instead of misreading the axes.
        Check: a ValueError naming the expected layout is raised.
        """
        encoder = MultiviewImageEncoder(_TwoScaleBackbone(), _ProjectionNeck())

        with self.assertRaisesRegex(ValueError, r"\(B, N, C, H, W\)"):
            encoder(torch.randn(3, 3, 32, 48))

    def test_checkpoint_keys_name_the_backbone_and_the_neck(self) -> None:
        """Test that the checkpoint keys name the backbone and the neck.

        Input: the state dict of an encoder.
        Expected: the submodules keep the ``img_backbone`` and ``img_neck`` names, so the models
        holding the encoder keep the checkpoint keys they had before it was shared.
        Check: the top-level key prefixes are exactly ``img_backbone`` and ``img_neck``.
        """
        encoder = MultiviewImageEncoder(_TwoScaleBackbone(), _ProjectionNeck())

        prefixes = {key.split(".")[0] for key in encoder.state_dict()}

        self.assertEqual(prefixes, {"img_backbone", "img_neck"})


class TestActivationCheckpointing(unittest.TestCase):
    """The checkpointed backbone and neck: same results, less held, only when a backward follows."""

    def test_outputs_and_gradients_match_the_plain_encoder(self) -> None:
        """Test that checkpointing changes neither the features nor the gradients.

        Input: a plain and a checkpointed encoder in training mode with the same weights, on the
        same images, and one backward of a loss over every level.
        Expected: the checkpoint drops activations and rebuilds them in the backward pass, so
        every level and the gradient of every parameter equal those of the plain encoder.
        Check: the levels are close, and every parameter has a gradient close to the plain one.
        """
        plain, checkpointed = _build_encoder_pair()

        plain_levels = plain(_images())
        checkpointed_levels = checkpointed(_images())
        _loss(plain_levels).backward()
        _loss(checkpointed_levels).backward()

        self.assertEqual(len(checkpointed_levels), len(plain_levels))
        for checkpointed_level, plain_level in zip(checkpointed_levels, plain_levels):
            torch.testing.assert_close(checkpointed_level, plain_level)
        plain_gradients = {name: param.grad for name, param in plain.named_parameters()}
        for name, param in checkpointed.named_parameters():
            self.assertIsNotNone(param.grad, name)
            torch.testing.assert_close(param.grad, plain_gradients[name], msg=name)

    def test_batch_norm_statistics_move_once_per_step(self) -> None:
        """Test that the recomputation in the backward pass updates no running statistics.

        Input: one training step of a plain and of a checkpointed encoder whose backbone holds
        batch normalizations.
        Expected: the backward pass runs the backbone a second time in training mode, which
        must not count as a second batch.
        Check: every buffer equals the one of the plain encoder and every batch count is 1.
        """
        plain, checkpointed = _build_encoder_pair()

        _loss(plain(_images())).backward()
        _loss(checkpointed(_images())).backward()

        plain_buffers = dict(plain.named_buffers())
        for name, buffer in checkpointed.named_buffers():
            torch.testing.assert_close(buffer, plain_buffers[name], msg=name)
        batch_counts = [
            int(buffer) for name, buffer in checkpointed.named_buffers() if "num_batches" in name
        ]
        self.assertTrue(batch_counts)
        self.assertEqual(set(batch_counts), {1})

    def test_the_backbone_and_the_neck_are_one_segment_each(self) -> None:
        """Test that a training forward checkpoints the backbone and then the neck.

        Input: a training forward of a checkpointed encoder with the checkpoint helper spied on.
        Expected: two segments, so the backward pass holds the activations of one at a time.
        Check: the helper is called with the backbone, then with the neck.
        """
        _, checkpointed = _build_encoder_pair()

        with patch.object(
            multiview_image_encoder,
            "checkpoint_block",
            wraps=activation_checkpointing.checkpoint_block,
        ) as checkpoint_call:
            checkpointed(_images())

        self.assertEqual(
            [call.args[0] for call in checkpoint_call.call_args_list],
            [checkpointed.img_backbone, checkpointed.img_neck],
        )

    def test_checkpoint_is_used_only_when_enabled_and_a_backward_follows(self) -> None:
        """Test that the plain encoder, evaluation and a forward without gradients run directly.

        Input: a training forward of the plain encoder, and of the checkpointed one an
        evaluation forward, a training forward under ``no_grad`` and ``feature_size``.
        Expected: nothing is recomputed without a backward pass, so none of them checkpoints.
        Check: the checkpoint helper is never called.
        """
        plain, checkpointed = _build_encoder_pair()

        with patch.object(
            multiview_image_encoder,
            "checkpoint_block",
            wraps=activation_checkpointing.checkpoint_block,
        ) as checkpoint_call:
            plain(_images())
            checkpointed.eval()
            checkpointed(_images())
            checkpointed.train()
            with torch.no_grad():
                checkpointed(_images())
            checkpointed.feature_size((32, 48))

        self.assertEqual(checkpoint_call.call_count, 0)


class TestFeatureSize(unittest.TestCase):
    """The size of the primary feature an image size gives, found on meta tensors."""

    def test_feature_size_is_the_size_of_the_primary_feature(self) -> None:
        """Test that the feature size of an image size is the size the encoder makes of it.

        Input: the two-scale backbone and the projection neck, with and without
        ``return_all_levels``, and a 35 x 50 image, which no stride divides.
        Expected: the size of the first neck level of a real 35 x 50 image.
        Check: ``feature_size((35, 50))`` against the shape of the encoded image.
        """
        for return_all_levels in (False, True):
            with self.subTest(return_all_levels=return_all_levels):
                encoder = MultiviewImageEncoder(
                    _TwoScaleBackbone(), _ProjectionNeck(), return_all_levels=return_all_levels
                )

                with torch.no_grad():
                    features = encoder(torch.randn(1, 1, 3, 35, 50))
                primary = features[0] if return_all_levels else features

                self.assertEqual(encoder.feature_size((35, 50)), tuple(primary.shape[-2:]))

    def test_feature_size_leaves_the_encoder_as_it_is(self) -> None:
        """Test that the feature size is found without running the encoder on data.

        Input: an encoder in training mode whose backbone ends in a batch norm, which updates
        its running statistics on every training forward.
        Expected: the statistics, the batch count and the training mode stay as they were.
        Check: the batch norm buffers and ``encoder.training`` after ``feature_size``.
        """
        backbone = nn.Sequential(nn.Conv2d(3, 8, kernel_size=4, stride=4), nn.BatchNorm2d(8))
        encoder = MultiviewImageEncoder(backbone, _TupleNeck()).train()

        self.assertEqual(encoder.feature_size((32, 48)), (8, 12))

        norm = backbone[1]
        self.assertTrue(encoder.training)
        torch.testing.assert_close(norm.running_mean, torch.zeros(8))
        torch.testing.assert_close(norm.running_var, torch.ones(8))
        self.assertEqual(norm.num_batches_tracked.item(), 0)
