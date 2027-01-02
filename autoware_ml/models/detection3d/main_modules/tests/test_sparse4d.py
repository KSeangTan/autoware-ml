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

"""Tests of the camera Sparse4D detector."""

from __future__ import annotations

from functools import partial
import tempfile
import unittest
from unittest.mock import Mock

import torch
import torch.nn as nn

from autoware_ml.dataclasses.batch.detection2d import Detection2DGTBatch, Detection2DGTSample
from autoware_ml.dataclasses.batch.frame_meta import FrameMetaBatch
from autoware_ml.dataclasses.geometry.images import ImageGTBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.datamodule.streaming_data_module import StreamingDataModule
from autoware_ml.metrics.base import MetricSuite
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.tests.eval_output_fixtures import evaluation_trainer
from autoware_ml.models.detection2d.heads.focal2d import FocalHead2D
from autoware_ml.models.detection3d.heads.sparse4d.ground_truth_encoders.denoising import (
    DenoisingQueryGenerator,
)
from autoware_ml.models.detection3d.heads.sparse4d.tests.image_fixtures import (
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    IMAGE_STRIDES,
    build_camera_head,
    lidar2image,
)
from autoware_ml.models.detection3d.main_modules.sparse4d import Sparse4DDetectionModel
from autoware_ml.models.detection3d.main_modules.sparse4d_modules.sparse4d_camera import (
    Sparse4DCamera,
)
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import build_inputs
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.types.geometry import Box2DFieldIndex

AUXILIARY_2D_LOSSES = {
    "loss_cls2d",
    "loss_heatmap2d",
    "loss_bbox2d",
    "loss_iou2d",
    "loss_centers2d",
}


class _StubImageBackbone(nn.Module):
    """One stride 4 convolution over the images."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, IMAGE_CHANNELS, kernel_size=4, stride=4)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.conv(images)


class _StubImageNeck(nn.Module):
    """The backbone map and a stride 2 convolution of it, the strides 4 and 8."""

    def __init__(self) -> None:
        super().__init__()
        self.down = nn.Conv2d(IMAGE_CHANNELS, IMAGE_CHANNELS, kernel_size=2, stride=2)

    def forward(self, features: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return features[0], self.down(features[0])


def _camera_network(strides: tuple[int, ...] = IMAGE_STRIDES) -> Sparse4DCamera:
    return Sparse4DCamera(_StubImageBackbone(), _StubImageNeck(), strides)


def _focal_head(
    strides: tuple[int, ...] = (8,), class_names: tuple[str, ...] = ("car", "pedestrian")
) -> FocalHead2D:
    """A small auxiliary 2D head over maps of the stub camera branch."""
    return FocalHead2D(
        class_names=class_names, in_channels=IMAGE_CHANNELS, embed_dims=32, strides=strides
    )


def _detector(
    auxiliary_2d_head: FocalHead2D | None = None,
    time_offset_embed: str | None = None,
    camera_network: Sparse4DCamera | None = None,
    optimizer_group_overrides: dict[str, dict[str, float]] | None = None,
    metric_suites: list[MetricSuite] | None = None,
) -> Sparse4DDetectionModel:
    """A small camera detector over the two cameras of the image fixtures."""
    torch.manual_seed(0)
    model = Sparse4DDetectionModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        camera_network=_camera_network() if camera_network is None else camera_network,
        bbox_head=build_camera_head(
            time_offset_embed=time_offset_embed,
            num_temp_instances=4,
            denoising=DenoisingQueryGenerator(query_budget=8),
        ),
        log_dict_configs=LogDictConfigs(on_step=False, on_epoch=True, prog_bar=False),
        auxiliary_2d_head=auxiliary_2d_head,
        optimizer=partial(torch.optim.AdamW, lr=1.0e-3),
        optimizer_group_overrides=optimizer_group_overrides,
        metric_suites=metric_suites,
    )
    # Outside a trainer there is nothing to log to
    model.log_dict = Mock()
    return model


def _frame(
    timestamp: float = 100.0, image_timestamps: torch.Tensor | None = None
) -> ModelBatchInputs:
    """One frame of the test scene with its metadata and the two cameras of the fixtures."""
    batch = build_inputs()
    detections = batch.multi_task_gt_batch.detection3d_gt_batch
    gt_batch = batch.multi_task_gt_batch._replace(
        detection3d_gt_batch=detections._replace(
            gt_bboxes_num_points=torch.full_like(detections.gt_bboxes_num_points, 5)
        ),
        frame_meta_batch=FrameMetaBatch(
            ego2globals=torch.eye(4)[None],
            scene_tokens=["db/scene/0"],
            timestamps=torch.tensor([timestamp], dtype=torch.float64),
            lanelet_map_paths=[None],
            key_frames=[True],
        ),
    )
    identity = torch.eye(4).expand(1, 2, 4, 4)
    return batch.replace(
        multi_task_gt_batch=gt_batch,
        image_data=ImageGTBatch(
            images=torch.randn((1, 2, 3, IMAGE_SIZE[0], IMAGE_SIZE[1])),
            depth_maps=None,
            camera_intrinsics=torch.eye(3).expand(1, 2, 3, 3),
            image_augmentation_matrices=identity,
            lidar2images=torch.stack([lidar2image(1.0), lidar2image(-1.0)])[None],
            lidar2cams=identity,
            calibration_statuses=None,
            timestamps=image_timestamps,
        ),
    )


def _with_2d_boxes(batch: ModelBatchInputs) -> ModelBatchInputs:
    """Give the front camera of the frame one box of class 0, the rear camera none."""
    sample = Detection2DGTSample(
        gt_bboxes_2d=[
            torch.tensor([[4.0, 2.0, 20.0, 12.0, 12.0, 7.0]]),
            torch.zeros(0, len(Box2DFieldIndex)),
        ],
        gt_labels_2d=[torch.zeros(1, dtype=torch.int32), torch.zeros(0, dtype=torch.int32)],
    )
    gt_batch = batch.multi_task_gt_batch._replace(
        detection2d_gt_batch=Detection2DGTBatch.collate_gt_samples([sample], max_num_2d_gt_bboxes=4)
    )
    return batch.replace(multi_task_gt_batch=gt_batch)


def _parameters_without_gradient(model: nn.Module) -> list[str]:
    return [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]


class TestSparse4DCamera(unittest.TestCase):
    """The camera branch and the image encoder it builds."""

    def test_activation_checkpointing_reaches_the_image_encoder(self) -> None:
        """Test that the branch hands its checkpointing setting to the image encoder.

        Input: a camera branch built without the setting and one built with it.
        Expected: the encoder checkpoints only when the branch was asked to.
        Check: ``image_encoder.activation_checkpointing`` of both branches.
        """
        plain = _camera_network()
        checkpointed = Sparse4DCamera(
            _StubImageBackbone(), _StubImageNeck(), IMAGE_STRIDES, activation_checkpointing=True
        )

        self.assertFalse(plain.image_encoder.activation_checkpointing)
        self.assertTrue(checkpointed.image_encoder.activation_checkpointing)


class TestSparse4DDetectionModel(unittest.TestCase):
    """Tests of the camera Sparse4D detector on the two cameras of the image fixtures."""

    def test_the_metrics_follow_the_memory_of_the_model(self) -> None:
        """
        Input: a small model.
        Expected: the metrics get the very rule the instance bank resets its memory by.
        """
        model = _detector()

        self.assertIs(model.stream_continuity, model.bbox_head.instance_bank.stream_continuity)

    def test_trains_on_a_stream_and_reaches_every_parameter(self) -> None:
        """
        Input: two frames of one scene 100 ms apart, with denoising queries.
        Expected: a finite loss on both frames, a gradient on every trainable parameter on
          the second one, and the lane continues its stream.
        """
        model = _detector().train()

        for timestamp in (100.0, 100.1):
            model.zero_grad()
            batch = _frame(timestamp)
            outputs = model(batch)
            metrics = model.compute_metrics(batch, outputs)
            metrics["loss"].backward()

            self.assertTrue(torch.isfinite(metrics["loss"]))
            self.assertIsNotNone(outputs.detection3d().sparse4d_head().denoising)

        self.assertEqual(_parameters_without_gradient(model), [])
        self.assertEqual(model.bbox_head.instance_bank.lane_continues.tolist(), [True])

    def test_reset_streams_starts_a_new_stream(self) -> None:
        """
        Input: two frames of one scene with the streams reset between them.
        Expected: the lane does not continue its stream on the second frame.
        """
        model = _detector().eval()

        with torch.no_grad():
            model(_frame(100.0))
            model.reset_streams()
            model(_frame(100.1))

        self.assertEqual(model.bbox_head.instance_bank.lane_continues.tolist(), [False])

    def test_optimizer_groups_follow_the_modules_the_overrides_name(self) -> None:
        """
        Input: a detector whose overrides train the image backbone at a tenth of the learning
          rate.
        Expected: the groups default and camera_network.image_encoder.img_backbone cover every parameter
          once, the backbone group holds the backbone alone and has a tenth of the learning
          rate.
        """
        model = _detector(
            optimizer_group_overrides={
                "camera_network.image_encoder.img_backbone": {"lr_scale": 0.1}
            }
        )

        groups = model.build_optimizer_groups()
        optimizer = model.configure_optimizers()
        optimizer = optimizer["optimizer"] if isinstance(optimizer, dict) else optimizer

        self.assertEqual(list(groups), ["default", "camera_network.image_encoder.img_backbone"])
        backbone = list(model.camera_network.image_encoder.img_backbone.parameters())
        self.assertEqual(
            [id(p) for p in groups["camera_network.image_encoder.img_backbone"]],
            [id(p) for p in backbone],
        )
        grouped = sum(len(parameters) for parameters in groups.values())
        self.assertEqual(grouped, len([p for p in model.parameters() if p.requires_grad]))
        rates = [group["lr"] for group in optimizer.param_groups]
        self.assertAlmostEqual(rates[0], 1.0e-3)
        self.assertAlmostEqual(rates[1], 1.0e-4)

    def test_auxiliary_2d_head_trains_the_image_features(self) -> None:
        """
        Input: a training frame with one 2D box in the front camera and the auxiliary head on
          the stride 8 map.
        Expected: 2D predictions for every token of both cameras, finite 2D losses and a
          gradient on every trainable parameter.
        """
        model = _detector(_focal_head()).train()
        batch = _with_2d_boxes(_frame())

        outputs = model(batch)
        metrics = model.compute_metrics(batch, outputs)
        metrics["loss"].backward()

        (auxiliary_2d,) = outputs.detection3d().sparse4d_head().auxiliary_2d
        # Both cameras of the frame, every token of the 2 x 4 map at stride 8
        self.assertEqual(tuple(auxiliary_2d.cls_scores.shape), (2, 8, 2))
        self.assertLessEqual(AUXILIARY_2D_LOSSES, set(metrics))
        for name in AUXILIARY_2D_LOSSES:
            self.assertTrue(torch.isfinite(metrics[name]), name)
        self.assertGreater(float(metrics["loss_bbox2d"]), 0.0)
        self.assertEqual(_parameters_without_gradient(model), [])

    def test_auxiliary_2d_head_reads_the_map_of_each_of_its_strides(self) -> None:
        """
        Input: a training frame with one 2D box in the front camera and the auxiliary head on
          the stride 8 and stride 4 maps, in that order.
        Expected: 2D predictions for every token of both cameras on the 2 x 4 map and then on
          the 4 x 8 map, and finite 2D losses.
        """
        model = _detector(_focal_head(strides=(8, 4))).train()
        batch = _with_2d_boxes(_frame())

        outputs = model(batch)
        metrics = model.compute_metrics(batch, outputs)

        auxiliary_2d = outputs.detection3d().sparse4d_head().auxiliary_2d
        self.assertEqual(
            [tuple(level.cls_scores.shape) for level in auxiliary_2d], [(2, 8, 2), (2, 32, 2)]
        )
        for name in AUXILIARY_2D_LOSSES:
            self.assertTrue(torch.isfinite(metrics[name]), name)

    def test_auxiliary_2d_head_adds_its_losses_to_the_total(self) -> None:
        """
        Input: the same frame through a detector with and without the auxiliary head, under
          one seed.
        Expected: the total of the detector with the head is the total without it plus the
          2D losses.
        """
        batch = _with_2d_boxes(_frame())
        plain = _detector().train()
        model = _detector(_focal_head()).train()

        # The same seed gives both detectors the same dropout and denoising noise
        torch.manual_seed(1)
        plain_metrics = plain.compute_metrics(batch, plain(batch))
        torch.manual_seed(1)
        metrics = model.compute_metrics(batch, model(batch))

        auxiliary_total = sum(metrics[name] for name in AUXILIARY_2D_LOSSES)
        self.assertFalse(AUXILIARY_2D_LOSSES & set(plain_metrics))
        self.assertTrue(
            torch.allclose(metrics["loss"], plain_metrics["loss"] + auxiliary_total, atol=1e-4)
        )

    def test_auxiliary_2d_head_does_not_run_in_evaluation(self) -> None:
        """
        Input: an evaluation frame without 2D boxes.
        Expected: no 2D outputs and no 2D losses.
        """
        model = _detector(_focal_head()).eval()
        batch = _frame()

        outputs = model(batch)
        metrics = model.compute_metrics(batch, outputs)

        self.assertIsNone(outputs.detection3d().sparse4d_head().auxiliary_2d)
        self.assertFalse(AUXILIARY_2D_LOSSES & set(metrics))

    def test_a_frame_padding_its_lane_trains_nothing(self) -> None:
        """
        Input: a training frame flagged as padding its streaming lane.
        Expected: every 2D loss is zero, as the frame is left out of the 3D and the 2D
          losses, and the 2D head still gets gradients.
        """
        model = _detector(_focal_head()).train()
        batch = _with_2d_boxes(_frame())
        gt_batch = batch.multi_task_gt_batch
        batch = batch.replace(
            multi_task_gt_batch=gt_batch._replace(
                padding_mask=torch.ones_like(gt_batch.padding_mask)
            )
        )

        metrics = model.compute_metrics(batch, model(batch))
        metrics["loss"].backward()

        for name in AUXILIARY_2D_LOSSES:
            self.assertEqual(float(metrics[name]), 0.0, name)
        for parameter in model.auxiliary_2d_head.parameters():
            self.assertIsNotNone(parameter.grad)

    def test_auxiliary_2d_head_needs_the_2d_boxes(self) -> None:
        """
        Input: a training frame without 2D boxes and a detector with the auxiliary head.
        Expected: a ValueError naming the transform that loads them.
        """
        model = _detector(_focal_head()).train()
        batch = _frame()

        with self.assertRaisesRegex(ValueError, "LoadAnnotations2DFromBoxes3D"):
            model.compute_metrics(batch, model(batch))

    def test_rejects_heads_that_do_not_fit_the_camera_branch(self) -> None:
        """
        Input: a camera branch of other strides than the head samples, an auxiliary head on a
          stride the branch does not return and one counting other classes.
        Expected: a ValueError naming the mismatch.
        """
        with self.assertRaisesRegex(ValueError, "samples the image strides"):
            _detector(camera_network=_camera_network((8, 16)))
        with self.assertRaisesRegex(ValueError, "strides of the camera branch"):
            _detector(_focal_head(strides=(8, 16)))
        with self.assertRaisesRegex(ValueError, "classes of bbox_head"):
            _detector(_focal_head(class_names=("car",)))

    def test_image_time_offsets_resolve_milliseconds_of_epoch_seconds(self) -> None:
        """
        Input: a frame at an epoch time and cameras 44 ms after and 20 ms before it.
        Expected: offsets of 0.044 s and -0.02 s, and none without image timestamps.
        """
        frame_time = 1.7e9
        image_timestamps = torch.tensor(
            [[frame_time + 0.044, frame_time - 0.02]], dtype=torch.float64
        )
        batch = _frame(frame_time, image_timestamps)
        frame_meta = batch.multi_task_gt_batch.frame_meta_batch

        offsets = Sparse4DDetectionModel._image_time_offsets(batch, frame_meta)

        self.assertEqual(offsets.dtype, torch.float32)
        self.assertTrue(torch.allclose(offsets, torch.tensor([[0.044, -0.02]]), atol=1e-6))
        self.assertIsNone(
            Sparse4DDetectionModel._image_time_offsets(_frame(frame_time), frame_meta)
        )

    def test_embeds_the_time_offsets_of_its_cameras(self) -> None:
        """
        Input: a detector embedding the time offsets, on a frame with and without image
          timestamps.
        Expected: finite predictions with the timestamps and a ValueError without them.
        """
        frame_time = 1.7e9
        image_timestamps = torch.tensor(
            [[frame_time + 0.044, frame_time - 0.02]], dtype=torch.float64
        )
        for time_offset_embed in ("standalone", "mix"):
            with self.subTest(time_offset_embed=time_offset_embed):
                model = _detector(time_offset_embed=time_offset_embed).eval()

                with torch.no_grad():
                    outputs = model(_frame(frame_time, image_timestamps))

                prediction = outputs.detection3d().sparse4d_head().prediction
                self.assertTrue(torch.isfinite(prediction).all())
                with self.assertRaisesRegex(ValueError, "carry none"):
                    model(_frame(frame_time))

    def test_forward_needs_the_images_and_the_frame_metadata(self) -> None:
        """
        Input: a frame without images, and one without frame metadata.
        Expected: a ValueError naming what is missing.
        """
        model = _detector().eval()
        batch = _frame()

        with self.assertRaisesRegex(ValueError, "needs the images"):
            model(batch.replace(image_data=None))
        with self.assertRaisesRegex(ValueError, "frame metadata"):
            model(
                batch.replace(
                    multi_task_gt_batch=batch.multi_task_gt_batch._replace(frame_meta_batch=None)
                )
            )

    def test_eval_output_carries_the_boxes_their_tracks_and_the_camera_projection(self) -> None:
        """
        Input: an evaluation frame.
        Expected: one eval frame whose predictions carry a track id per box, and whose frame
          metadata carries the projection and the size of the images for the camera filters.
        """
        model = _detector().eval()
        batch = _frame()

        with torch.no_grad():
            outputs = model(batch)
        decoded = model.decode_outputs(batch, outputs)
        eval_output = model.build_eval_output(batch, decoded)
        predictions = decoded.detection3d_predictions

        frames = eval_output.detection3d.frames
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0].bboxes_3d.shape[0], predictions[0].instance_ids.shape[0])
        self.assertEqual(frames[0].frame_meta.image_size, IMAGE_SIZE)
        self.assertTrue(
            torch.equal(frames[0].frame_meta.lidar2images, batch.image_data.lidar2images[0])
        )

    def test_validation_hooks_score_the_raw_outputs_of_a_step(self) -> None:
        """
        Input: the raw outputs of an evaluation frame, given to the validation hooks as Lightning
          gives them.
        Expected: the detection suite takes the frame and the epoch end logs its mAP.
        """
        suite = Detection3DMetricSuite(components=[MeanAP(thresholds=(0.5,))])
        model = _detector(metric_suites=[suite]).eval()
        batch = _frame()
        batch = batch.replace(
            multi_task_gt_batch=batch.multi_task_gt_batch._replace(sample_indices=(0,))
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        trainer = evaluation_trainer(directory.name, num_frames=1)
        trainer.datamodule = Mock(spec=StreamingDataModule)
        model.trainer = trainer
        model.setup("validate")

        with torch.no_grad():
            outputs = model(batch)
        model.on_validation_epoch_start()
        model.on_validation_batch_end({"model_outputs": outputs}, batch, batch_idx=0)
        model.on_validation_epoch_end()

        self.assertIn("val/det3d/mAP", model.log_dict.call_args.args[0])
