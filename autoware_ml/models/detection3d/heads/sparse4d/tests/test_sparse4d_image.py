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

"""Tests of the image sampling of the Sparse4D head and of the camera head built on it."""

from __future__ import annotations

from dataclasses import replace
import unittest

import torch

from autoware_ml.models.detection3d.heads.sparse4d.assigner import Sparse4DAssigner
from autoware_ml.models.detection3d.heads.sparse4d.banks.instance_bank import InstanceBank
from autoware_ml.models.detection3d.heads.sparse4d.criterion import Sparse4DCriterion
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth_encoders.denoising import (
    DenoisingQueryGenerator,
)
from autoware_ml.models.detection3d.heads.sparse4d.image_aggregation import (
    PROJECTION_DIM,
    ImageDeformableAggregation,
    Sparse4DImageConfig,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoint_aggregation import (
    KeypointFeatureAggregation,
)
from autoware_ml.models.detection3d.heads.sparse4d.keypoints import SparseBox3DKeyPointsGenerator
from autoware_ml.models.detection3d.heads.sparse4d.sparse4d_head import (
    Sparse4DHead,
    Sparse4DTrackingConfig,
)
from autoware_ml.models.detection3d.heads.sparse4d.tests.image_fixtures import (
    IMAGE_CHANNELS,
    IMAGE_STRIDES,
    build_camera_head,
    forward_camera_frame,
    image_features,
)
from autoware_ml.models.detection3d.task_modules.bbox_coders import (
    NORMALIZED_BOX3D_DIM,
    NormalizedBox3DChannel,
)
from autoware_ml.models.multi.sparse4d.tests.sparse4d_fixtures import (
    build_sparse4d_head,
    gt_batch,
    head_loss,
    make_anchor,
    random_stage,
)

EMBED_DIMS = 32


def _build_head(with_grid: bool, with_image: bool) -> Sparse4DHead:
    """Build a head with the voxel grid of the lidar sampling, the image settings or both."""
    return Sparse4DHead(
        num_classes=2,
        embed_dims=EMBED_DIMS,
        instance_bank=InstanceBank(
            num_anchor=8, embed_dims=EMBED_DIMS, anchor=make_anchor(), num_temp_instances=2
        ),
        tracking=Sparse4DTrackingConfig(min_observed_points=1, track_birth_score=0.0),
        assigner=Sparse4DAssigner(),
        criterion=Sparse4DCriterion(),
        point_cloud_range=[0.0, 0.0, -4.0, 8.0, 8.0, 4.0] if with_grid else None,
        grid_size=1.0 if with_grid else None,
        feature_strides=(1,) if with_grid else None,
        image=Sparse4DImageConfig(strides=IMAGE_STRIDES, channels=IMAGE_CHANNELS)
        if with_image
        else None,
    )


CAR = torch.tensor([[4.0, 4.0, 0.0, 4.0, 2.0, 1.5, 0.0, 0.0, 0.0]])


def _block(
    camera_embed: bool = True,
    time_offset_embed: str | None = None,
    time_offset_shift: bool = False,
    detach_sampling_anchor: bool = False,
) -> ImageDeformableAggregation:
    """An image sampling block with one fixed keypoint at the anchor center and two learned."""
    torch.manual_seed(0)
    return ImageDeformableAggregation(
        embed_dims=EMBED_DIMS,
        image_channels=IMAGE_CHANNELS,
        num_groups=4,
        num_levels=len(IMAGE_STRIDES),
        kps_generator=SparseBox3DKeyPointsGenerator(
            embed_dims=EMBED_DIMS, fix_scale=((0.0, 0.0, 0.0),), num_learnable_pts=2
        ),
        camera_embed=camera_embed,
        time_offset_embed=time_offset_embed,
        time_offset_shift=time_offset_shift,
        detach_sampling_anchor=detach_sampling_anchor,
    )


def _anchor(x: float, y: float, velocity: tuple[float, float] = (0.0, 0.0)) -> torch.Tensor:
    """One unit box at ``(x, y)`` on the ground, heading along ``x``."""
    anchor = torch.zeros(1, 1, NORMALIZED_BOX3D_DIM)
    anchor[..., NormalizedBox3DChannel.X] = x
    anchor[..., NormalizedBox3DChannel.Y] = y
    anchor[..., NormalizedBox3DChannel.COS_YAW] = 1.0
    anchor[..., NormalizedBox3DChannel.VELOCITY_X] = velocity[0]
    anchor[..., NormalizedBox3DChannel.VELOCITY_Y] = velocity[1]
    return anchor


def _with_time_offsets(offsets: tuple[float, float], views: tuple[float, float] = (1.0, -1.0)):
    """The image features of the test scene with the time offset of its two cameras."""
    return replace(image_features(views=views), time_offsets=torch.tensor([offsets]))


class TestImageDeformableAggregation(unittest.TestCase):
    """Tests of the sampling of the image pyramid at the keypoints of the anchors."""

    def test_reads_the_cameras_that_see_the_anchor_alone(self) -> None:
        """
        Input: an anchor in the middle of the scene, a front camera looking at it and a rear
          camera looking away.
        Expected: the instance feature changes and only the maps of the front camera get a
          gradient.
        """
        block = _block().eval()
        images = image_features()
        instance_feature = torch.randn(1, 1, EMBED_DIMS)

        updated = block(instance_feature, _anchor(4.0, 4.0), torch.zeros(1, 1, EMBED_DIMS), images)
        updated.sum().backward()

        self.assertFalse(torch.allclose(updated, instance_feature))
        for level in images.levels:
            self.assertGreater(float(level.grad[:, 0].abs().sum()), 0.0)
            self.assertEqual(float(level.grad[:, 1].abs().sum()), 0.0)

    def test_an_anchor_no_camera_sees_gets_no_image_features(self) -> None:
        """
        Input: an anchor in the scene and the rear camera alone.
        Expected: the instance feature gets the bias of the output projection and nothing else.
        """
        block = _block().eval()
        instance_feature = torch.randn(1, 1, EMBED_DIMS)

        updated = block(
            instance_feature,
            _anchor(4.0, 4.0),
            torch.zeros(1, 1, EMBED_DIMS),
            image_features(views=(-1.0,)),
        )

        self.assertTrue(torch.isfinite(updated).all())
        self.assertTrue(torch.allclose(updated, instance_feature + block.output_proj.bias))

    def test_weights_sum_to_one_over_the_samples_the_cameras_see(self) -> None:
        """
        Input: three anchors, the front camera sees the first at every keypoint, the second at
          one keypoint and the third nowhere.
        Expected: the weights of the first two sum to one per feature group, the third has
          none, and no weight is on a sample no camera sees.
        """
        block = _block().eval()
        query = torch.randn(1, 3, EMBED_DIMS)
        visible = torch.zeros(1, 2, 3, block.num_pts, dtype=torch.bool)
        visible[0, 0, 0] = True
        visible[0, 0, 1, 0] = True

        weights = block._weights(query, image_features(), visible)

        self.assertEqual(tuple(weights.shape), (1, 3, 2, len(IMAGE_STRIDES), block.num_pts, 4))
        totals = weights.sum(dim=(2, 3, 4))
        self.assertTrue(torch.allclose(totals[0, :2], torch.ones(2, 4)))
        self.assertTrue(torch.all(totals[0, 2] == 0.0))
        self.assertTrue(torch.all(weights[:, :, 1] == 0.0))
        self.assertTrue(torch.all(weights[0, 1, 0, :, 1:] == 0.0))

    def test_tells_the_cameras_apart_by_their_projection(self) -> None:
        """
        Input: two cameras whose projections differ, with and without the camera embedding.
        Expected: the weights of the two cameras differ with the embedding and are equal
          without it.
        """
        images = image_features(views=(1.0, 1.0))
        moved = images.lidar2image.clone()
        moved[:, 1, 0, 3] += 4.0
        images = replace(images, lidar2image=moved)
        query = torch.randn(1, 1, EMBED_DIMS)
        visible = torch.ones(1, 2, 1, 3, dtype=torch.bool)

        def camera_weights(camera_embed: bool) -> torch.Tensor:
            block = _block(camera_embed).eval()
            torch.nn.init.normal_(block.weights_fc.weight)
            return block._weights(query, images, visible)

        with_embedding = camera_weights(True)
        without_embedding = camera_weights(False)

        self.assertFalse(torch.allclose(with_embedding[:, :, 0], with_embedding[:, :, 1]))
        self.assertTrue(torch.allclose(without_embedding[:, :, 0], without_embedding[:, :, 1]))

    def test_tells_the_cameras_apart_by_their_time_offset(self) -> None:
        """
        Input: two cameras of one projection with different and with equal time offsets, for
          every way of embedding the offset.
        Expected: the weights of the cameras differ only when the offsets differ and are
          embedded.
        """
        query = torch.randn(1, 1, EMBED_DIMS)
        visible = torch.ones(1, 2, 1, 3, dtype=torch.bool)

        def camera_weights(
            camera_embed: bool, embed: str | None, offsets: tuple[float, float]
        ) -> torch.Tensor:
            block = _block(camera_embed, embed).eval()
            torch.nn.init.normal_(block.weights_fc.weight)
            return block._weights(query, _with_time_offsets(offsets, views=(1.0, 1.0)), visible)

        for camera_embed, embed in ((True, "standalone"), (False, "standalone"), (True, "mix")):
            with self.subTest(camera_embed=camera_embed, time_offset_embed=embed):
                apart = camera_weights(camera_embed, embed, (-0.02, 0.08))
                alike = camera_weights(camera_embed, embed, (0.04, 0.04))
                without = camera_weights(camera_embed, None, (-0.02, 0.08))

                self.assertFalse(torch.allclose(apart[:, :, 0], apart[:, :, 1]))
                self.assertTrue(torch.allclose(alike[:, :, 0], alike[:, :, 1]))
                self.assertTrue(torch.allclose(without[:, :, 0], without[:, :, 1]))

    def test_clamps_the_time_offset_of_a_mismatched_camera_frame(self) -> None:
        """
        Input: offsets of 50 ms and 400 ms at the default scale of 100 ms.
        Expected: the scaled offsets are 0.5 and the clamp of 2.
        """
        block = _block(time_offset_embed="standalone")

        scaled = block._scaled_time_offsets(_with_time_offsets((0.05, 0.4)))

        self.assertEqual(tuple(scaled.shape), (1, 2, 1))
        self.assertTrue(torch.allclose(scaled.flatten(), torch.tensor([0.5, 2.0])))

    def test_builds_the_encoders_of_its_time_offset_embedding(self) -> None:
        """
        Input: blocks embedding the time offset standalone, mixed and not at all.
        Expected: standalone has an encoder of its own, mix one more input of the camera
          encoder, and neither without the embedding.
        """
        standalone = _block(time_offset_embed="standalone")
        mix = _block(time_offset_embed="mix")
        without = _block()

        self.assertIsNotNone(standalone.time_offset_encoder)
        self.assertEqual(standalone.camera_encoder[0].in_features, PROJECTION_DIM)
        self.assertIsNone(mix.time_offset_encoder)
        self.assertEqual(mix.camera_encoder[0].in_features, PROJECTION_DIM + 1)
        self.assertIsNone(without.time_offset_encoder)
        self.assertEqual(without.camera_encoder[0].in_features, PROJECTION_DIM)

    def test_rejects_time_offset_embeddings_that_do_not_fit(self) -> None:
        """
        Input: an unknown embedding, and mix without the camera embedding.
        Expected: a ValueError naming the setting.
        """
        with self.assertRaisesRegex(ValueError, "standalone, mix or None"):
            _block(True, "concat")
        with self.assertRaisesRegex(ValueError, "set camera_embed"):
            _block(False, "mix")

    def test_reading_the_time_offsets_needs_them(self) -> None:
        """
        Input: blocks that embed the time offsets or shift by them, and image features
          without offsets.
        Expected: a ValueError saying the features carry none.
        """
        blocks = (
            _block(time_offset_embed="standalone"),
            _block(time_offset_embed="mix"),
            _block(time_offset_shift=True),
        )
        for block in blocks:
            with self.assertRaisesRegex(ValueError, "carry none"):
                block(
                    torch.zeros(1, 1, EMBED_DIMS),
                    _anchor(4.0, 4.0),
                    torch.zeros(1, 1, EMBED_DIMS),
                    image_features(),
                )

    def test_samples_a_moving_anchor_where_it_is_in_the_image(self) -> None:
        """
        Input: an anchor moving at (10, -5) m/s and a front camera firing 50 ms after the
          frame.
        Expected: the block reads what it reads for the anchor placed 50 ms ahead with a
          camera firing with the frame, and a standing anchor reads the same either way.
        """
        block = _block(time_offset_shift=True).eval()
        instance_feature = torch.randn(1, 1, EMBED_DIMS)
        anchor_embed = torch.zeros(1, 1, EMBED_DIMS)
        velocity = (10.0, -5.0)

        def read(anchor: torch.Tensor, offsets: tuple[float, float]) -> torch.Tensor:
            return block(instance_feature, anchor, anchor_embed, _with_time_offsets(offsets))

        moving = _anchor(4.0, 4.0, velocity)
        shifted = read(moving, (0.05, 0.0))
        # 4 m + 10 m/s over 50 ms and 4 m - 5 m/s over 50 ms
        moved = _anchor(4.5, 3.75, velocity)

        self.assertTrue(torch.allclose(shifted, read(moved, (0.0, 0.0)), atol=1e-5))
        self.assertFalse(torch.allclose(shifted, read(moving, (0.0, 0.0)), atol=1e-5))
        standing = _anchor(4.0, 4.0)
        self.assertTrue(torch.equal(read(standing, (0.05, 0.0)), read(standing, (0.0, 0.0))))

    def test_shifts_every_camera_by_its_own_time_offset(self) -> None:
        """
        Input: an anchor moving at (10, -5) m/s and cameras 50 ms after and 20 ms before the
          frame.
        Expected: the shifts are (0.5, -0.25, 0) m and (-0.2, 0.1, 0) m.
        """
        block = _block(time_offset_shift=True)

        shifts = block._camera_shifts(
            _anchor(4.0, 4.0, (10.0, -5.0)), _with_time_offsets((0.05, -0.02))
        )

        self.assertEqual(tuple(shifts.shape), (1, 2, 1, 3))
        expected = torch.tensor([[0.5, -0.25, 0.0], [-0.2, 0.1, 0.0]])
        self.assertTrue(torch.allclose(shifts[0, :, 0], expected))

    def test_the_time_offset_shift_does_not_train_the_velocity(self) -> None:
        """
        Input: an anchor whose center and velocity track gradients, sampled with the shift.
        Expected: the samples give the center a gradient and the velocity none, and the anchor
          is left as it was.
        """
        block = _block(time_offset_shift=True).eval()
        velocity = torch.tensor([10.0, -5.0], requires_grad=True)
        center = torch.tensor([4.0, 4.0], requires_grad=True)
        still = _anchor(4.0, 4.0)
        anchor = torch.cat([center[None, None], still[..., 2:8], velocity[None, None]], dim=-1)
        before = anchor.detach().clone()

        block(
            torch.randn(1, 1, EMBED_DIMS),
            anchor,
            torch.zeros(1, 1, EMBED_DIMS),
            _with_time_offsets((0.05, 0.0)),
        ).sum().backward()

        self.assertGreater(float(center.grad.abs().sum()), 0.0)
        self.assertTrue(velocity.grad is None or float(velocity.grad.abs().sum()) == 0.0)
        self.assertTrue(torch.equal(anchor.detach(), before))

    def test_a_detached_sampling_anchor_gets_no_gradient(self) -> None:
        """
        Input: an anchor that tracks gradients, sampled with and without detaching it.
        Expected: the same features either way, a gradient on the anchor only without the detach,
          and one on the learnable keypoint offsets and on the image features either way.
        """
        outputs = {}
        for detach in (False, True):
            with self.subTest(detach_sampling_anchor=detach):
                block = _block(detach_sampling_anchor=detach).eval()
                anchor = _anchor(4.0, 4.0).requires_grad_()
                images = image_features(views=(1.0, -1.0))
                torch.manual_seed(1)

                outputs[detach] = block(
                    torch.randn(1, 1, EMBED_DIMS), anchor, torch.zeros(1, 1, EMBED_DIMS), images
                )
                outputs[detach].sum().backward()

                self.assertEqual(anchor.grad is None, detach)
                offsets = block.kps_generator.learnable_fc.weight.grad
                self.assertGreater(float(offsets.abs().sum()), 0.0)
                for level in images.levels:
                    self.assertGreater(float(level.grad.abs().sum()), 0.0)
        self.assertTrue(torch.equal(outputs[False], outputs[True]))

    def test_checks_the_number_of_strides(self) -> None:
        """
        Input: a block of two strides and a pyramid of one.
        Expected: a ValueError naming the strides the block samples.
        """
        images = image_features()
        one_stride = replace(images, levels=images.levels[:1], strides=images.strides[:1])

        with self.assertRaisesRegex(ValueError, "samples 2 strides"):
            _block()(
                torch.zeros(1, 1, EMBED_DIMS),
                _anchor(4.0, 4.0),
                torch.zeros(1, 1, EMBED_DIMS),
                one_stride,
            )

    def test_image_features_check_the_time_offsets_against_the_cameras(self) -> None:
        """
        Input: two cameras and three time offsets.
        Expected: a ValueError naming the time offsets.
        """
        with self.assertRaisesRegex(ValueError, "time offsets must be"):
            replace(image_features(), time_offsets=torch.zeros(1, 3))


class TestSparse4DCameraHead(unittest.TestCase):
    """Tests of the Sparse4D head sampling the image pyramid in the place of the voxels."""

    def test_every_block_samples_the_images_and_looks_up_no_voxels(self) -> None:
        """
        Input: a camera head.
        Expected: every decoder block samples with the image aggregation and the head holds no
          voxel grid.
        """
        head = build_camera_head()

        self.assertEqual(len(head.level_grids), 0)
        for block in head.blocks:
            self.assertIsInstance(block.image_deformable, ImageDeformableAggregation)
            self.assertIsNone(block.bev_deformable)

    def test_every_block_takes_the_detach_of_the_sampling_anchor(self) -> None:
        """
        Input: camera heads with the default image settings and with the detach set.
        Expected: no block detaches its sampling anchor by default, and every block does when set.
        """
        for head, expected in (
            (build_camera_head(), False),
            (build_camera_head(detach_sampling_anchor=True), True),
        ):
            with self.subTest(detach_sampling_anchor=expected):
                for block in head.blocks:
                    self.assertEqual(block.image_deformable.detach_sampling_anchor, expected)

    def test_trains_on_the_images(self) -> None:
        """
        Input: a camera head in training with one ground truth box and denoising queries.
        Expected: finite outputs of both decoder layers, a finite loss, a gradient on every
          map of the pyramid and on every trainable parameter but the temporal attention the
          first frame of a stream does not read.
        """
        head = build_camera_head(denoising=DenoisingQueryGenerator(query_budget=4)).train()
        images = image_features()
        ground_truth = gt_batch([CAR], [torch.tensor([1])])

        outputs = forward_camera_frame(head, images, gt_detections=ground_truth)
        losses = head_loss(head, outputs, ground_truth, [0])
        losses["loss"].backward()

        self.assertEqual(tuple(outputs.prediction.shape), (1, 2, 8, NORMALIZED_BOX3D_DIM))
        self.assertTrue(torch.isfinite(outputs.prediction).all())
        self.assertTrue(torch.isfinite(losses["loss"]))
        for level in images.levels:
            self.assertGreater(float(level.grad.abs().sum()), 0.0)
        aggregation = head.blocks[0].image_deformable
        for name, parameter in aggregation.named_parameters():
            if name.startswith("output_proj") or name.startswith("kps_generator"):
                self.assertIsNotNone(parameter.grad, name)

    def test_carries_its_instances_from_one_frame_to_the_next(self) -> None:
        """
        Input: two frames of one scene 100 ms apart.
        Expected: finite outputs on the second frame, and the lane continues its stream.
        """
        head = build_camera_head(num_temp_instances=4).eval()

        with torch.no_grad():
            forward_camera_frame(head, image_features(seed=0), timestamp=100.0)
            outputs = forward_camera_frame(head, image_features(seed=1), timestamp=100.1)

        self.assertTrue(torch.isfinite(outputs.prediction).all())
        self.assertEqual(head.instance_bank.lane_continues.tolist(), [True])

    def test_trains_the_time_offset_embedding(self) -> None:
        """
        Input: camera heads embedding the time offsets standalone and mixed, with sampling
          weights that are not zero.
        Expected: the encoder of the offset, or the input of the camera encoder that reads
          it, gets a gradient.
        """
        for time_offset_embed in ("standalone", "mix"):
            with self.subTest(time_offset_embed=time_offset_embed):
                head = build_camera_head(time_offset_embed=time_offset_embed)
                # The weights of a new block are zero, the embedding trains once they are not
                for block in head.blocks:
                    torch.nn.init.normal_(block.image_deformable.weights_fc.weight, std=0.1)

                outputs = forward_camera_frame(head, _with_time_offsets((0.044, -0.02)))
                (outputs.classification.sum() + outputs.prediction.sum()).backward()

                aggregation = head.blocks[0].image_deformable
                if time_offset_embed == "standalone":
                    for parameter in aggregation.time_offset_encoder.parameters():
                        self.assertGreater(float(parameter.grad.abs().sum()), 0.0)
                else:
                    # The last input of the camera encoder of mix is the time offset
                    offset_weights = aggregation.camera_encoder[0].weight.grad[:, -1]
                    self.assertGreater(float(offset_weights.abs().sum()), 0.0)

    def test_reads_the_features_it_samples_alone(self) -> None:
        """
        Input: a camera head given encoder stages or nothing, and a lidar head given image
          features.
        Expected: a ValueError naming the features the head is given against what it samples.
        """
        camera_head = build_camera_head()
        lidar_head = build_sparse4d_head(make_anchor())
        stages = [random_stage((8, 8, 8), 16)]
        frame = {
            "timestamps_seconds": torch.tensor([100.0], dtype=torch.float64),
            "lidar2global": torch.eye(4, dtype=torch.float64)[None],
            "scene_tokens": ["scene"],
        }

        with self.assertRaisesRegex(ValueError, "given the encoder stages exactly"):
            camera_head(
                stages,
                frame["timestamps_seconds"],
                frame["lidar2global"],
                frame["scene_tokens"],
                image_features=image_features(),
            )
        with self.assertRaisesRegex(ValueError, "given the image features exactly"):
            camera_head(
                None, frame["timestamps_seconds"], frame["lidar2global"], frame["scene_tokens"]
            )
        with self.assertRaisesRegex(ValueError, "given the image features exactly"):
            lidar_head(
                stages,
                frame["timestamps_seconds"],
                frame["lidar2global"],
                frame["scene_tokens"],
                image_features=image_features(),
            )

    def test_checks_the_strides_of_the_pyramid(self) -> None:
        """
        Input: a camera head of two strides and a pyramid of one.
        Expected: a ValueError naming the strides the head samples.
        """
        images = image_features()
        one_stride = replace(images, levels=images.levels[:1], strides=images.strides[:1])

        with self.assertRaisesRegex(ValueError, "samples the image strides"):
            forward_camera_frame(build_camera_head(), one_stride)

    def test_rejects_a_head_that_samples_nothing_or_half_a_voxel_grid(self) -> None:
        """
        Input: a head with neither the voxel grid nor the image settings, and a head with the
          range of the voxel grid alone.
        Expected: a ValueError naming what the head needs.
        """
        with self.assertRaisesRegex(ValueError, "A lidar head needs"):
            _build_head(with_grid=False, with_image=False)
        with self.assertRaisesRegex(ValueError, "needs all of point_cloud_range"):
            Sparse4DHead(
                num_classes=2,
                embed_dims=EMBED_DIMS,
                instance_bank=InstanceBank(
                    num_anchor=8, embed_dims=EMBED_DIMS, anchor=make_anchor(), num_temp_instances=2
                ),
                tracking=Sparse4DTrackingConfig(min_observed_points=1, track_birth_score=0.0),
                assigner=Sparse4DAssigner(),
                criterion=Sparse4DCriterion(),
                point_cloud_range=[0.0, 0.0, -4.0, 8.0, 8.0, 4.0],
            )

    def test_samples_the_lidar_and_the_images_together(self) -> None:
        """
        Input: a head with the voxel grid and the image settings, given the encoder stages and
          the image features of a frame.
        Expected: every block holds the lidar and the image sampling, the outputs are finite and
          a gradient reaches the voxel features and the image features.
        """
        head = _build_head(with_grid=True, with_image=True)
        stage = random_stage((8, 8, 8), 16, requires_grad=True)
        images = image_features()

        outputs = head(
            [stage],
            torch.tensor([100.0], dtype=torch.float64),
            torch.eye(4, dtype=torch.float64)[None],
            ["scene"],
            image_features=images,
        )
        outputs.prediction.sum().backward()

        for block in head.blocks:
            self.assertIsInstance(block.bev_deformable, KeypointFeatureAggregation)
            self.assertIsInstance(block.image_deformable, ImageDeformableAggregation)
        self.assertTrue(bool(torch.isfinite(outputs.prediction).all()))
        self.assertGreater(float(stage.feat.grad.abs().sum()), 0.0)
        self.assertGreater(float(images.levels[0].grad.abs().sum()), 0.0)

    def test_a_head_of_both_needs_both_features(self) -> None:
        """
        Input: a head with the voxel grid and the image settings given the encoder stages alone.
        Expected: a ValueError naming the image features.
        """
        head = _build_head(with_grid=True, with_image=True)

        with self.assertRaisesRegex(ValueError, "given the image features exactly"):
            head(
                [random_stage((8, 8, 8), 16)],
                torch.tensor([100.0], dtype=torch.float64),
                torch.eye(4, dtype=torch.float64)[None],
                ["scene"],
            )

    def test_has_no_temporal_export_yet(self) -> None:
        """
        Input: the temporal export of a camera head.
        Expected: a NotImplementedError.
        """
        head = build_camera_head()

        with self.assertRaises(NotImplementedError):
            head.forward_temporal_export([], head.temporal_state_export_inputs(torch.device("cpu")))
