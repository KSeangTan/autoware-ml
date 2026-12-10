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

"""Tests for the Sparse4D detector on the BEVFusion lidar network."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from autoware_ml.models.detection3d.heads.sparse4d.sparse4d_head import (
    Sparse4DHead,
)
from autoware_ml.models.detection3d.heads.sparse4d.sparse_query_head import (
    TEMPORAL_STATE_INPUT_NAMES,
)
from autoware_ml.dataclasses.batch.detection2d import Detection2DGTBatch, Detection2DGTSample
from autoware_ml.dataclasses.geometry.images import ImageGTBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.models.detection2d.heads.focal2d import FocalHead2D
from autoware_ml.models.detection3d.main_modules.sparse4d import Sparse4DDetectionModel
from autoware_ml.models.detection3d.main_modules.sparse4ds.sparse4d_camera import Sparse4DCamera
from autoware_ml.models.detection3d.main_modules.sparse4ds.tests.lidar_fixtures import (
    NECK_CHANNELS,
    build_lidar_network,
)
from autoware_ml.models.detection3d.tests.ptv3_detection3d_fixtures import build_inputs
from autoware_ml.models.detection3d.tests.sparse4d_fixtures import (
    build_sparse4d_head,
    make_anchor_file,
)
from autoware_ml.models.detection3d.tests.sparse4d_image_fixtures import (
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    IMAGE_STRIDES,
    lidar2image,
)
from autoware_ml.models.module_base_model import LogDictConfigs
from autoware_ml.models.multi.tests.test_ptv3_det3d_seg3d_sparse4d import frame_inputs
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.types.geometry import Box2DFieldIndex


def _build_head(
    tmp_path: Path, num_temp_instances: int = 0, dn_query_budget: int = 0
) -> Sparse4DHead:
    """Build a small head sampling the one metre cells of the neck map at the keypoints."""
    return build_sparse4d_head(
        make_anchor_file(tmp_path),
        num_temp_instances=num_temp_instances,
        dn_query_budget=dn_query_budget,
        lidar_sampling="bev",
        bev_cell_size=1.0,
        bev_channels=NECK_CHANNELS,
    )


def _build_model(
    tmp_path: Path, num_temp_instances: int = 0, dn_query_budget: int = 0
) -> Sparse4DDetectionModel:
    """Build a small detector over the stub lidar branch."""
    torch.manual_seed(0)
    return Sparse4DDetectionModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        lidar_network=build_lidar_network(),
        camera_network=None,
        bbox_head=_build_head(tmp_path, num_temp_instances, dn_query_budget),
        log_dict_configs=LogDictConfigs(prog_bar=False),
    )


def test_a_branch_is_required(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lidar_network, a camera_network or both"):
        Sparse4DDetectionModel(
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
            lidar_network=None,
            camera_network=None,
            bbox_head=_build_head(tmp_path),
            log_dict_configs=LogDictConfigs(prog_bar=False),
        )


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


def _camera_network() -> Sparse4DCamera:
    return Sparse4DCamera(_StubImageBackbone(), _StubImageNeck(), IMAGE_STRIDES)


def _with_images(
    batch: ModelBatchInputs, timestamps: torch.Tensor | None = None
) -> ModelBatchInputs:
    """Add the front and the rear camera of the image fixtures to a batch of one frame."""
    projection = torch.stack([lidar2image(1.0), lidar2image(-1.0)])[None]
    identity = torch.eye(4).expand(1, 2, 4, 4)
    return batch.replace(
        image_data=ImageGTBatch(
            images=torch.randn(1, 2, 3, *IMAGE_SIZE),
            depth_maps=None,
            camera_intrinsics=torch.eye(3).expand(1, 2, 3, 3),
            image_augmentation_matrices=identity,
            lidar2images=projection,
            lidar2cams=identity,
            calibration_statuses=None,
            timestamps=timestamps,
        )
    )


def test_a_lidar_only_detector_keeps_one_optimizer_group(tmp_path: Path) -> None:
    model = _build_model(tmp_path)

    groups = model.build_optimizer_groups()

    assert list(groups) == ["default"]
    assert len(groups["default"]) == sum(p.requires_grad for p in model.parameters())


def test_the_image_backbone_and_neck_train_at_a_fraction_of_the_learning_rate(
    tmp_path: Path,
) -> None:
    model = Sparse4DDetectionModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        lidar_network=None,
        camera_network=_camera_network(),
        bbox_head=build_sparse4d_head(
            make_anchor_file(tmp_path),
            lidar_sampling="none",
            image_strides=IMAGE_STRIDES,
            image_channels=IMAGE_CHANNELS,
        ),
        log_dict_configs=LogDictConfigs(prog_bar=False),
        optimizer=partial(torch.optim.AdamW, lr=1e-4),
        optimizer_group_overrides={
            "img_backbone": {"lr_scale": 0.1},
            "img_neck": {"lr_scale": 0.5},
        },
    )

    optimizer = model.configure_optimizers()
    learning_rates = {
        id(parameter): group["lr"]
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    # Every trainable parameter is optimized once, in the group of its module
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert len(learning_rates) == len(trainable)
    assert sum(len(group["params"]) for group in optimizer.param_groups) == len(learning_rates)
    for name, parameter in trainable.items():
        expected = (
            1e-5
            if name.startswith("camera_network.img_backbone.")
            else 5e-5
            if name.startswith("camera_network.img_neck.")
            else 1e-4
        )
        assert learning_rates[id(parameter)] == pytest.approx(expected), name


@pytest.mark.parametrize("lidar_sampling", ["bev", "bev_attention", "none"])
def test_detector_trains_on_the_images_and_reaches_every_parameter(
    tmp_path: Path, lidar_sampling: str
) -> None:
    torch.manual_seed(0)
    with_lidar = lidar_sampling != "none"
    lidar_settings = {"bev_cell_size": 1.0, "bev_channels": NECK_CHANNELS} if with_lidar else {}
    model = Sparse4DDetectionModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        lidar_network=build_lidar_network() if with_lidar else None,
        camera_network=_camera_network(),
        bbox_head=build_sparse4d_head(
            make_anchor_file(tmp_path),
            lidar_sampling=lidar_sampling,
            image_strides=IMAGE_STRIDES,
            image_channels=IMAGE_CHANNELS,
            num_temp_instances=4,
            dn_query_budget=8,
            **lidar_settings,
        ),
        log_dict_configs=LogDictConfigs(prog_bar=False),
    )

    for frame_index in range(2):
        model.zero_grad()
        batch = _with_images(frame_inputs(torch.device("cpu"), 100.0 + 0.1 * frame_index))
        outputs = model(batch)
        metrics = model.compute_metrics(batch, outputs)
        metrics["loss"].backward()

        assert torch.isfinite(metrics["loss"])
        missing = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]
        assert missing == []

    assert model.bbox_head.instance_bank._slot_valid.tolist() == [True]


def _camera_detector(tmp_path: Path, **head_settings: object) -> Sparse4DDetectionModel:
    """Build a small camera only detector over the stub camera branch."""
    torch.manual_seed(0)
    return Sparse4DDetectionModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        lidar_network=None,
        camera_network=_camera_network(),
        bbox_head=build_sparse4d_head(
            make_anchor_file(tmp_path),
            lidar_sampling="none",
            image_strides=IMAGE_STRIDES,
            image_channels=IMAGE_CHANNELS,
            **head_settings,
        ),
        log_dict_configs=LogDictConfigs(prog_bar=False),
    )


def _focal_head(
    stride: int = 8, class_names: tuple[str, ...] = ("car", "pedestrian")
) -> FocalHead2D:
    """Build a small auxiliary 2D head over one map of the stub camera branch."""
    return FocalHead2D(
        class_names=class_names, in_channels=IMAGE_CHANNELS, embed_dims=32, stride=stride
    )


def _with_2d_boxes(batch: ModelBatchInputs) -> ModelBatchInputs:
    """Give the front camera of every sample one box of class 0, the rear camera none."""
    rows = torch.tensor([[4.0, 2.0, 20.0, 12.0, 12.0, 7.0]])
    samples = [
        Detection2DGTSample(
            gt_bboxes_2d=[rows, torch.zeros(0, len(Box2DFieldIndex))],
            gt_labels_2d=[torch.zeros(1, dtype=torch.int32), torch.zeros(0, dtype=torch.int32)],
        )
        for _ in range(batch.batch_size())
    ]
    gt_batch = batch.multi_task_gt_batch._replace(
        detection2d_gt_batch=Detection2DGTBatch.collate_gt_samples(samples, max_num_2d_gt_bboxes=4)
    )
    return batch.replace(multi_task_gt_batch=gt_batch)


AUXILIARY_2D_LOSSES = {
    "loss_cls2d",
    "loss_heatmap2d",
    "loss_bbox2d",
    "loss_iou2d",
    "loss_centers2d",
}


def test_auxiliary_2d_head_trains_the_image_features(tmp_path: Path) -> None:
    model = _camera_detector(tmp_path)
    model.auxiliary_2d_head = _focal_head()
    batch = _with_2d_boxes(_with_images(frame_inputs(torch.device("cpu"), 100.0)))

    outputs = model(batch)
    metrics = model.compute_metrics(batch, outputs)
    metrics["loss"].backward()

    auxiliary_2d = outputs.detection3d().sparse4d_head().auxiliary_2d
    height, width = IMAGE_SIZE
    # Both cameras of the frame, every token of the stride 8 map
    assert auxiliary_2d.cls_scores.shape == (2, (height // 8) * (width // 8), 2)
    assert AUXILIARY_2D_LOSSES <= set(metrics)
    assert all(torch.isfinite(metrics[name]) for name in AUXILIARY_2D_LOSSES)
    assert float(metrics["loss_bbox2d"]) > 0.0
    missing = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    assert missing == []


def test_auxiliary_2d_head_adds_its_losses_to_the_total(tmp_path: Path) -> None:
    batch = _with_2d_boxes(_with_images(frame_inputs(torch.device("cpu"), 100.0)))
    plain = _camera_detector(tmp_path)
    model = _camera_detector(tmp_path)
    model.auxiliary_2d_head = _focal_head()

    # The same seed gives both detectors the same dropout and denoising noise
    torch.manual_seed(1)
    plain_metrics = plain.compute_metrics(batch, plain(batch))
    torch.manual_seed(1)
    metrics = model.compute_metrics(batch, model(batch))

    auxiliary_total = sum(metrics[name] for name in AUXILIARY_2D_LOSSES)
    assert not AUXILIARY_2D_LOSSES & set(plain_metrics)
    assert torch.allclose(metrics["loss"], plain_metrics["loss"] + auxiliary_total, atol=1e-5)


def test_auxiliary_2d_head_does_not_run_in_evaluation(tmp_path: Path) -> None:
    model = _camera_detector(tmp_path)
    model.auxiliary_2d_head = _focal_head()
    model.eval()
    # No 2D boxes: evaluation serves none
    batch = _with_images(frame_inputs(torch.device("cpu"), 100.0))

    outputs = model(batch)
    metrics = model.compute_metrics(batch, outputs)

    assert outputs.detection3d().sparse4d_head().auxiliary_2d is None
    assert not AUXILIARY_2D_LOSSES & set(metrics)


def test_auxiliary_2d_head_leaves_out_the_frames_without_detection_supervision(
    tmp_path: Path,
) -> None:
    model = _camera_detector(tmp_path)
    model.auxiliary_2d_head = _focal_head()
    batch = _with_2d_boxes(_with_images(frame_inputs(torch.device("cpu"), 100.0)))
    gt_batch = batch.multi_task_gt_batch
    batch = batch.replace(
        multi_task_gt_batch=gt_batch._replace(padding_mask=torch.ones_like(gt_batch.padding_mask))
    )

    metrics = model.compute_metrics(batch, model(batch))
    metrics["loss"].backward()

    assert float(metrics["loss"]) == 0.0
    assert all(float(metrics[name]) == 0.0 for name in AUXILIARY_2D_LOSSES)
    assert all(parameter.grad is not None for parameter in model.auxiliary_2d_head.parameters())


def test_auxiliary_2d_head_needs_the_2d_boxes(tmp_path: Path) -> None:
    model = _camera_detector(tmp_path)
    model.auxiliary_2d_head = _focal_head()
    batch = _with_images(frame_inputs(torch.device("cpu"), 100.0))

    with pytest.raises(ValueError, match="LoadAnnotations2DFromBoxes3D"):
        model.compute_metrics(batch, model(batch))


def _detector_with_2d_head(
    tmp_path: Path, auxiliary_2d_head: FocalHead2D, with_camera: bool = True
) -> Sparse4DDetectionModel:
    """Build a detector with an auxiliary 2D head, over the camera or the lidar branch."""
    return Sparse4DDetectionModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        lidar_network=None if with_camera else build_lidar_network(),
        camera_network=_camera_network() if with_camera else None,
        bbox_head=build_sparse4d_head(
            make_anchor_file(tmp_path),
            lidar_sampling="none",
            image_strides=IMAGE_STRIDES,
            image_channels=IMAGE_CHANNELS,
        )
        if with_camera
        else _build_head(tmp_path),
        log_dict_configs=LogDictConfigs(prog_bar=False),
        auxiliary_2d_head=auxiliary_2d_head,
    )


def test_auxiliary_2d_head_needs_a_camera_branch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs a camera_network"):
        _detector_with_2d_head(tmp_path, _focal_head(), with_camera=False)


def test_auxiliary_2d_head_reads_a_stride_of_the_camera_branch(tmp_path: Path) -> None:
    assert _detector_with_2d_head(tmp_path, _focal_head(stride=4)).auxiliary_2d_head.stride == 4
    with pytest.raises(ValueError, match="one of the strides of the camera branch"):
        _detector_with_2d_head(tmp_path, _focal_head(stride=16))


def test_auxiliary_2d_head_counts_the_classes_of_the_head(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="classes of bbox_head"):
        _detector_with_2d_head(tmp_path, _focal_head(class_names=("car",)))


def test_image_time_offsets_resolve_milliseconds_of_epoch_seconds(tmp_path: Path) -> None:
    frame_time = 1.7e9
    image_timestamps = torch.tensor([[frame_time + 0.044, frame_time - 0.02]], dtype=torch.float64)
    batch = _with_images(frame_inputs(torch.device("cpu"), frame_time), image_timestamps)

    offsets = Sparse4DDetectionModel._image_time_offsets(batch)

    assert offsets.dtype == torch.float32 and offsets.shape == (1, 2)
    assert torch.allclose(offsets, torch.tensor([[0.044, -0.02]]), atol=1e-6)
    assert Sparse4DDetectionModel._image_time_offsets(_with_images(batch)) is None


@pytest.mark.parametrize("time_offset_embed", ["standalone", "mix"])
def test_detector_embeds_the_time_offsets_of_its_cameras(
    tmp_path: Path, time_offset_embed: str
) -> None:
    model = _camera_detector(tmp_path, image_time_offset_embed=time_offset_embed)
    frame_time = 1.7e9
    image_timestamps = torch.tensor([[frame_time + 0.044, frame_time - 0.02]], dtype=torch.float64)
    batch = _with_images(frame_inputs(torch.device("cpu"), frame_time), image_timestamps)

    outputs = model(batch)
    metrics = model.compute_metrics(batch, outputs)

    assert torch.isfinite(metrics["loss"])
    with pytest.raises(ValueError, match="carry none"):
        model(_with_images(batch))


def test_camera_branch_needs_the_images(tmp_path: Path) -> None:
    model = Sparse4DDetectionModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        lidar_network=None,
        camera_network=_camera_network(),
        bbox_head=build_sparse4d_head(
            make_anchor_file(tmp_path),
            lidar_sampling="none",
            image_strides=IMAGE_STRIDES,
            image_channels=IMAGE_CHANNELS,
        ),
        log_dict_configs=LogDictConfigs(prog_bar=False),
    )

    with pytest.raises(ValueError, match="needs the images"):
        model(frame_inputs(torch.device("cpu"), 100.0))


def test_camera_branch_checks_the_maps_of_its_neck() -> None:
    camera_network = Sparse4DCamera(_StubImageBackbone(), _StubImageNeck(), (4,))

    with pytest.raises(ValueError, match="returned 2 maps"):
        camera_network(torch.zeros(1, 2, 3, *IMAGE_SIZE), torch.eye(4).expand(1, 2, 4, 4))
    with pytest.raises(ValueError, match="needs the strides"):
        Sparse4DCamera(_StubImageBackbone(), _StubImageNeck(), ())


def test_export_covers_the_lidar_only_detector(tmp_path: Path) -> None:
    model = Sparse4DDetectionModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        lidar_network=build_lidar_network(),
        camera_network=_camera_network(),
        bbox_head=_build_head(tmp_path),
        log_dict_configs=LogDictConfigs(prog_bar=False),
    )

    with pytest.raises(NotImplementedError, match="camera"):
        model.build_export_specs(frame_inputs(torch.device("cpu"), 100.0))


def test_the_local_attention_of_the_head_follows_the_training_epoch(tmp_path: Path) -> None:
    torch.manual_seed(0)
    head = build_sparse4d_head(
        make_anchor_file(tmp_path),
        lidar_sampling="bev_attention",
        bev_cell_size=1.0,
        bev_channels=NECK_CHANNELS,
        local_attention=True,
        local_attention_radii=[[0, 3.0], [2, None]],
    )
    model = Sparse4DDetectionModel(
        data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
        lidar_network=build_lidar_network(),
        camera_network=None,
        bbox_head=head,
        log_dict_configs=LogDictConfigs(prog_bar=False),
    )

    def radius_at(epoch: int) -> float:
        model._trainer = SimpleNamespace(current_epoch=epoch)
        model.on_train_epoch_start()
        return float(head.deformable[0].local_radius)

    assert [radius_at(epoch) for epoch in range(4)] == [3.0, 3.0, float("inf"), float("inf")]


def test_temporal_detector_trains_on_a_stream_and_reaches_every_parameter(
    tmp_path: Path,
) -> None:
    device = torch.device("cpu")
    model = _build_model(tmp_path, num_temp_instances=4, dn_query_budget=8)

    for frame_index in range(2):
        model.zero_grad()
        batch = frame_inputs(device, 100.0 + 0.1 * frame_index)
        outputs = model(batch)
        metrics = model.compute_metrics(batch, outputs)
        metrics["loss"].backward()

        assert torch.isfinite(metrics["loss"])
        assert outputs.segmentation3d_head_outputs is None
        missing = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and parameter.grad is None
        ]
        assert missing == []

    # The second frame of the scene reads the instances the first one cached
    assert model.bbox_head.instance_bank._slot_valid.tolist() == [True]


def test_detector_eval_output_and_predictions_carry_boxes_only(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = _build_model(tmp_path, num_temp_instances=4).eval()

    eval_outputs = []
    with torch.no_grad():
        for frame_index in range(2):
            batch = frame_inputs(device, 100.0 + 0.1 * frame_index)
            outputs = model(batch)
            eval_outputs.append(model.build_eval_output(batch, outputs))
        predictions = model.decode_outputs(batch, outputs)

    first, second = (eval_output.detection3d.frames[0] for eval_output in eval_outputs)
    assert first.frame_meta.scene_token == "db/scene/0"
    assert first.gt_observed.all()
    assert first.stream_id == second.stream_id
    assert all(eval_output.segmentation3d is None for eval_output in eval_outputs)
    assert predictions.detection3d_predictions[0].bboxes_3d.shape[1] == 9
    assert predictions.segmentation3d_predictions is None


def test_forward_needs_frame_metadata(tmp_path: Path) -> None:
    model = _build_model(tmp_path)
    with pytest.raises(ValueError, match="frame metadata"):
        model(build_inputs())


def test_forward_needs_voxels(tmp_path: Path) -> None:
    model = _build_model(tmp_path)
    batch = frame_inputs(torch.device("cpu"), 100.0)
    with pytest.raises(ValueError, match="voxels"):
        model(batch.replace(voxels_data=None))


def test_export_spec_takes_the_voxels_and_the_bank_state_of_the_last_frame(
    tmp_path: Path,
) -> None:
    device = torch.device("cpu")
    model = _build_model(tmp_path, num_temp_instances=4).eval()
    batch = frame_inputs(device, 100.0)

    specs = model.build_export_specs(batch)
    spec = specs["sparse4d_lidar"]
    with torch.no_grad():
        first = dict(zip(spec.output_names, spec.module(*spec.args), strict=True))

    assert list(specs) == ["sparse4d_lidar"]
    assert spec.input_names[:3] == ["voxels", "coors", "num_points_per_voxel"]
    assert spec.input_names[3:] == list(TEMPORAL_STATE_INPUT_NAMES)
    assert len(spec.args) == len(spec.input_names)
    # The runtime layout: single sample voxels with (z, y, x) coordinates
    assert spec.args[1].shape[1] == 3
    assert spec.output_names[:3] == ["classification", "prediction", "quality"]
    assert spec.output_names[-1] == "temp_query_index_out"
    assert first["temp_anchor_out"].shape == (1, 4, 10)
    assert first["temp_query_index_out"].shape == (1, 4)
    # The export copy is prepared apart from the trained model
    assert spec.module.lidar_network.pts_middle_encoder.exportable
    assert not model.lidar_network.pts_middle_encoder.exportable


def test_exported_graph_reads_the_state_of_the_last_frame(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = _build_model(tmp_path, num_temp_instances=4).eval()
    spec = model.build_export_specs(frame_inputs(device, 100.0))["sparse4d_lidar"]
    voxel_args = spec.args[:3]

    with torch.no_grad():
        first = dict(zip(spec.output_names, spec.module(*spec.args), strict=True))
        second = dict(
            zip(
                spec.output_names,
                spec.module(
                    voxel_args[0],
                    voxel_args[1],
                    voxel_args[2],
                    first["temp_instance_feature_out"],
                    first["temp_anchor_out"],
                    first["temp_confidence_out"],
                    torch.ones(1, device=device),
                    torch.full((1,), 0.1, device=device),
                    torch.eye(4, device=device)[None],
                ),
                strict=True,
            )
        )

    assert second["classification"].shape == first["classification"].shape
    assert not torch.equal(second["classification"], first["classification"])
