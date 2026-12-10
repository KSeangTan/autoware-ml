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

"""Sparse4D detector.

This module contains the high-level Sparse4D detector wrapper. A temporal head needs scenario
streams, see ``DataModule(streaming=True)``. Its export carries the instance bank state through
the inputs and the outputs of the graph.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaBatch
from autoware_ml.dataclasses.models.detection2d.head_outputs import FocalHead2DOutputs
from autoware_ml.dataclasses.models.detection3d.head_outputs import (
    Detection3DHeadOutputs,
    Sparse4DHeadOutputs,
)
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.metrics.base import MetricSuite
from autoware_ml.metrics.detection3d.eval_output import detection3d_eval_output
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.models.detection2d.heads.focal2d import FocalHead2D
from autoware_ml.models.detection3d.heads.sparse4d.sparse4d_head import Sparse4DHead
from autoware_ml.models.detection3d.main_modules.sparse4ds.export_wrappers import (
    build_sparse4d_lidar_export_spec,
)
from autoware_ml.models.detection3d.main_modules.sparse4ds.sparse4d_camera import Sparse4DCamera
from autoware_ml.models.detection3d.main_modules.sparse4ds.sparse4d_lidar import Sparse4DLidar
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.ops.deformable_aggregation.image_deformable_aggregation import ImageFeatures
from autoware_ml.models.multi.ptv3_det3d_seg3d import (
    detection3d_frame_mask,
    detection3d_gt_batch,
    empty_unsupervised_predictions,
)
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.utils.deploy import ExportSpec


class Sparse4DDetectionModel(ModuleBaseModel):
    """Compose a Sparse4D detector with lidar and camera branches.

    The head reads the BEV map of the lidar branch and the image pyramid of the camera branch
    with separate blocks, and carries the most confident instances from one frame of a scenario
    to the next. The two branches are complete on their own and meet in the instance features of
    the head alone, so a detector runs with the lidar branch, the camera branch or both.
    """

    def __init__(
        self,
        data_preprocessor: DataPreprocessor,
        lidar_network: Sparse4DLidar | None,
        camera_network: Sparse4DCamera | None,
        bbox_head: Sparse4DHead,
        log_dict_configs: LogDictConfigs,
        auxiliary_2d_head: FocalHead2D | None = None,
        optimizer: Callable[..., Optimizer] | None = None,
        scheduler: Callable[[Optimizer], LRScheduler] | None = None,
        optimizer_group_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        scheduler_config: Mapping[str, Any] | None = None,
        metrics: Sequence[MetricSuite] | None = None,
    ) -> None:
        """Initialize the Sparse4D detector.

        Args:
            data_preprocessor: Preprocessor for the model inputs.
            lidar_network: Lidar branch returning the BEV map the lidar blocks of the head read,
                None for a camera only detector.
            camera_network: Camera branch returning the image pyramid the image blocks of the
                head read, None for a lidar only detector.
            bbox_head: Sparse4D query head.
            log_dict_configs: Logging configuration for training and validation.
            auxiliary_2d_head: Optional auxiliary 2D head that supervises the image features in
                training, on the map of the camera branch at its stride; inference and the
                exported graphs never run it. Its classes are those of ``bbox_head``, in the
                same order.
            optimizer: Optimizer factory.
            scheduler: Scheduler factory.
            optimizer_group_overrides: Optimizer overrides keyed by optimizer group name, see
                :meth:`build_optimizer_groups`. ``{"img_backbone": {"lr_scale": 0.1}}`` trains
                the image backbone at a tenth of the learning rate of the optimizer.
            scheduler_config: Lightning scheduler metadata such as ``interval``.
            metrics: Detection metrics accumulated during validation and test.

        Raises:
            ValueError: If neither branch is given, or if ``auxiliary_2d_head`` comes without a
                camera branch, reads a stride the camera branch does not return or does not
                count the classes of ``bbox_head``.
        """
        super().__init__(
            data_preprocessor=data_preprocessor,
            optimizer=optimizer,
            scheduler=scheduler,
            optimizer_group_overrides=optimizer_group_overrides,
            scheduler_config=scheduler_config,
            metrics=metrics,
            log_dict_configs=log_dict_configs,
        )
        if lidar_network is None and camera_network is None:
            raise ValueError("Sparse4D needs a lidar_network, a camera_network or both.")
        self.lidar_network = lidar_network
        self.camera_network = camera_network
        self.bbox_head = bbox_head
        if auxiliary_2d_head is not None:
            if camera_network is None:
                raise ValueError("The auxiliary 2D head of Sparse4D needs a camera_network.")
            if auxiliary_2d_head.stride not in camera_network.feature_strides:
                raise ValueError(
                    f"auxiliary_2d_head.stride must be one of the strides of the camera branch "
                    f"{camera_network.feature_strides}, got {auxiliary_2d_head.stride}."
                )
            # The 2D labels are the labels of the projected 3D boxes, so the logits of the 2D
            # head follow the classes of the 3D head.
            if auxiliary_2d_head.num_classes != bbox_head.num_classes:
                raise ValueError(
                    f"auxiliary_2d_head must list the {bbox_head.num_classes} classes of "
                    f"bbox_head in its order, got {auxiliary_2d_head.class_names}."
                )
        self.auxiliary_2d_head = auxiliary_2d_head

    def build_optimizer_groups(self) -> dict[str, list[torch.nn.Parameter]]:
        """Split the parameters into the image backbone, the image neck and the rest.

        A pretrained image backbone and neck usually train slower than the head, so a detector
        with a camera branch gives each a group of its own, ``img_backbone`` and ``img_neck``,
        for ``optimizer_group_overrides`` to slow down. A lidar only detector keeps the single
        ``default`` group.

        Returns:
            The trainable parameters of every group, ``default`` holding the rest of the model.
        """
        groups: dict[str, list[torch.nn.Parameter]] = {}
        if self.camera_network is not None:
            for name in ("img_backbone", "img_neck"):
                module = getattr(self.camera_network, name)
                groups[name] = [p for p in module.parameters() if p.requires_grad]
        grouped = {id(p) for params in groups.values() for p in params}
        default = [p for p in self.parameters() if p.requires_grad and id(p) not in grouped]
        return {"default": default, **groups}

    def on_train_epoch_start(self) -> None:
        """Move the head to the training epoch, its local attention follows the epochs."""
        super().on_train_epoch_start()
        self.bbox_head.set_epoch(self.current_epoch)

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
        """Run the branches and the Sparse4D head on one batch of frames.

        Args:
            multi_task_batch_inputs: Model inputs with the voxels, the images, the frame
                metadata and the detection ground truth.

        Returns:
            The Sparse4D head outputs, with the auxiliary 2D outputs in training.

        Raises:
            ValueError: If the batch carries no frame metadata, or misses the voxels or the
                images of a branch.
        """
        frame_meta = self._frame_meta(multi_task_batch_inputs)
        bev_map = None if self.lidar_network is None else self._lidar_bev(multi_task_batch_inputs)
        image_features = (
            None if self.camera_network is None else self._image_features(multi_task_batch_inputs)
        )
        det3d_outputs = self._run_head(bev_map, multi_task_batch_inputs, frame_meta, image_features)
        if self.auxiliary_2d_head is not None and self.training:
            det3d_outputs = det3d_outputs.model_copy(
                update={"auxiliary_2d": self._auxiliary_2d_outputs(image_features)}
            )
        return ModelOutputs(
            detection3d_head_outputs=Detection3DHeadOutputs(
                center_head_outputs=None,
                transfusion_head_outputs=None,
                sparse4d_head_outputs=det3d_outputs,
            )
        )

    @staticmethod
    def _frame_meta(multi_task_batch_inputs: ModelBatchInputs) -> FrameMetaBatch:
        """Read the frame metadata the head places every frame of a stream with.

        Args:
            multi_task_batch_inputs: Model inputs of the batch.

        Returns:
            The frame metadata of every sample.

        Raises:
            ValueError: If the batch carries no frame metadata.
        """
        frame_meta = multi_task_batch_inputs.multi_task_gt_batch.frame_meta_batch
        if frame_meta is None:
            raise ValueError("The Sparse4D head needs the frame metadata of every sample.")
        return frame_meta

    def _lidar_bev(self, multi_task_batch_inputs: ModelBatchInputs) -> torch.Tensor:
        """Run the lidar branch on the voxels of the batch.

        Args:
            multi_task_batch_inputs: Model inputs with the voxels.

        Returns:
            The BEV map the head samples.

        Raises:
            ValueError: If the batch carries no voxels.
        """
        voxels_data = multi_task_batch_inputs.voxels_data
        if voxels_data is None:
            raise ValueError("Sparse4D needs the voxels of a voxelizer in the model inputs.")
        # Call the module rather than its forward so module hooks (model summary sizes and
        # FLOP counting) see the branch. The sparse middle encoder consumes ``(batch, z, y, x)``
        # coordinates.
        return self.lidar_network(
            voxels=voxels_data.voxels,
            coords=voxels_data.batch_zyx_coords(),
            num_points=voxels_data.num_points,
            batch_size=multi_task_batch_inputs.multi_task_gt_batch.batch_size,
        )

    def _image_features(self, multi_task_batch_inputs: ModelBatchInputs) -> ImageFeatures:
        """Run the camera branch on the images of the batch.

        Args:
            multi_task_batch_inputs: Model inputs with the images and their calibration.

        Returns:
            The image pyramid the head samples, with the projection of every camera.

        Raises:
            ValueError: If the batch carries no images.
        """
        image_data = multi_task_batch_inputs.image_data
        if image_data is None:
            raise ValueError("The Sparse4D camera branch needs the images in the model inputs.")
        return self.camera_network(
            image_batch=image_data.images,
            lidar2images=image_data.lidar2images,
            time_offsets=self._image_time_offsets(multi_task_batch_inputs),
        )

    def _auxiliary_2d_outputs(self, image_features: ImageFeatures) -> FocalHead2DOutputs:
        """Run the auxiliary 2D head on the map of the image pyramid at its stride.

        Args:
            image_features: Image pyramid of the camera branch.

        Returns:
            The dense 2D predictions of every image of the batch.
        """
        level = image_features.strides.index(self.auxiliary_2d_head.stride)
        image_height, image_width = image_features.image_size
        return self.auxiliary_2d_head(
            image_features.levels[level], image_height=image_height, image_width=image_width
        )

    @staticmethod
    def _image_time_offsets(multi_task_batch_inputs: ModelBatchInputs) -> torch.Tensor | None:
        """Capture time of every image against the time of its lidar frame.

        The cameras of a frame do not fire with the lidar, each one is some tens of milliseconds
        off it. The difference is taken in float64, where epoch seconds still resolve
        milliseconds, and served in float32.

        Args:
            multi_task_batch_inputs: Model inputs with the images and the frame metadata.

        Returns:
            The offsets ``(B, V)`` in seconds, positive for an image taken after the lidar
            frame. None when the batch carries no image timestamps or no frame metadata.
        """
        image_data = multi_task_batch_inputs.image_data
        frame_meta = multi_task_batch_inputs.multi_task_gt_batch.frame_meta_batch
        if image_data is None or image_data.timestamps is None or frame_meta is None:
            return None
        image_timestamps = image_data.timestamps.to(torch.float64)
        frame_timestamps = frame_meta.timestamps.to(image_timestamps)
        return (image_timestamps - frame_timestamps[:, None]).float()

    def _run_head(
        self,
        bev_map: torch.Tensor | None,
        multi_task_batch_inputs: ModelBatchInputs,
        frame_meta: FrameMetaBatch,
        image_features: ImageFeatures | None = None,
    ) -> Sparse4DHeadOutputs:
        """Run the head over the lidar and the image features of a batch.

        The frame metadata places every frame of a stream for the temporal head, the boxes feed
        the denoising queries and their instance ids and point counts the tracks.

        Args:
            bev_map: BEV map of the lidar branch the head samples, None without the branch.
            multi_task_batch_inputs: Model inputs with the detection ground truth.
            frame_meta: Frame metadata of every sample, see :meth:`_frame_meta`.
            image_features: Image pyramid of the camera branch, None without the branch.

        Returns:
            The head outputs.
        """
        gt_detections = detection3d_gt_batch(multi_task_batch_inputs)
        return self.bbox_head(
            bev_map,
            timestamps_seconds=frame_meta.timestamps,
            lidar2global=frame_meta.ego2globals,
            scene_tokens=frame_meta.scene_tokens,
            gt_boxes=gt_detections.valid_bboxes_3d(),
            gt_labels=gt_detections.valid_labels_3d(),
            gt_instance_ids=gt_detections.valid_bboxes_instance_ids(),
            gt_num_points=gt_detections.valid_bboxes_num_points(),
            context=self.head_context(multi_task_batch_inputs),
            image_features=image_features,
        )

    def head_context(self, multi_task_batch_inputs: ModelBatchInputs) -> Any:
        """Frame context of the head of a subclass detector, none for this one."""
        return None

    def compute_metrics(
        self, multi_task_batch_inputs: ModelBatchInputs, multi_task_outputs: ModelOutputs
    ) -> dict[str, torch.Tensor]:
        """Compute the detection losses of one step over the frames with boxes.

        Frames without ground-truth boxes and samples that only pad a streaming lane take no
        part in the loss. Without any such frame the loss is zero with gradients, which keeps
        the detection branch visible to DDP. In training the auxiliary 2D head adds its
        ``loss_*2d`` terms over the same frames.

        Args:
            multi_task_batch_inputs: Model inputs with the ground truth, and in training with
                an auxiliary 2D head the 2D boxes of every camera.
            multi_task_outputs: Raw outputs from :meth:`forward`.

        Returns:
            The losses of the heads, ``loss`` the total.

        Raises:
            ValueError: If the auxiliary 2D head trains without 2D boxes.
        """
        det3d_outputs = multi_task_outputs.detection3d().sparse4d_head()
        gt_detections = detection3d_gt_batch(multi_task_batch_inputs)
        padding_mask = multi_task_batch_inputs.multi_task_gt_batch.padding_mask
        det3d_mask = detection3d_frame_mask(gt_detections) & ~padding_mask.to(
            gt_detections.gt_bboxes_3d.device
        )
        if not bool(det3d_mask.any()):
            graph_tensors = [
                det3d_outputs.classification,
                det3d_outputs.prediction,
                det3d_outputs.quality,
            ]
            metrics = {"loss": sum(tensor.float().sum() for tensor in graph_tensors) * 0.0}
        else:
            supervised = det3d_mask.tolist()
            lanes = det3d_mask.nonzero().flatten().tolist()
            supervised_outputs = det3d_outputs.select_samples(det3d_mask)
            det3d_targets = self.bbox_head.assign(
                supervised_outputs,
                _flagged(gt_detections.valid_bboxes_3d(), supervised),
                _flagged(gt_detections.valid_labels_3d(), supervised),
                _flagged(gt_detections.valid_bboxes_instance_ids(), supervised),
                lanes,
            )
            metrics = self.bbox_head.loss_from_targets(supervised_outputs, det3d_targets, lanes)
        if self.auxiliary_2d_head is not None and self.training:
            auxiliary_losses = self._auxiliary_2d_losses(
                multi_task_batch_inputs, det3d_outputs, det3d_mask
            )
            metrics.update(auxiliary_losses)
            metrics["loss"] = metrics["loss"] + sum(auxiliary_losses.values())
        self._log_step_metrics(metrics, multi_task_batch_inputs)
        return metrics

    def _auxiliary_2d_losses(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        det3d_outputs: Sparse4DHeadOutputs,
        det3d_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute the losses of the auxiliary 2D head over the frames with detection supervision.

        The 2D boxes are the projections of the 3D boxes, so a frame the 3D head does not
        supervise, one without boxes or one padding a streaming lane, is not a background
        frame for the 2D head either: its 2D boxes are left out and the tokens of its images
        get no classification and no heatmap weight. Without any supervised frame the losses
        are zero with gradients.

        Args:
            multi_task_batch_inputs: Model inputs with the 2D boxes of every camera.
            det3d_outputs: Outputs of the head with the auxiliary 2D outputs.
            det3d_mask: True for every frame with detection supervision.

        Returns:
            The ``loss_*2d`` terms.

        Raises:
            ValueError: If the batch carries no 2D boxes or the outputs no 2D predictions.
        """
        detection2d = multi_task_batch_inputs.multi_task_gt_batch.detection2d_gt_batch
        if detection2d is None or det3d_outputs.auxiliary_2d is None:
            raise ValueError(
                "The auxiliary 2D head trains on the 2D boxes of the batch; add "
                "LoadAnnotations2DFromBoxes3D to the training transforms."
            )
        return self.auxiliary_2d_head.loss(
            det3d_outputs.auxiliary_2d, detection2d, padding_mask=~det3d_mask
        )

    def _log_step_metrics(
        self, metrics: Mapping[str, torch.Tensor], multi_task_batch_inputs: ModelBatchInputs
    ) -> None:
        """Log the per-step values of rank 0 in training, to watch the convergence in an epoch.

        The per layer losses are logged for the last decoder layer only.

        Args:
            metrics: Losses of the step.
            multi_task_batch_inputs: Model inputs of the step.
        """
        if not self.training:
            return
        self.log_dict(
            {
                f"train_step/{name}": value.detach()
                for name, value in metrics.items()
                if "_layer_" not in name or "_layer_-1_" in name
            },
            on_step=True,
            on_epoch=False,
            batch_size=self.get_log_batch_size(multi_task_batch_inputs),
        )

    def build_eval_output(self, batch: ModelBatchInputs, outputs: ModelOutputs) -> EvalOutput:
        """Decode the detections and pair them with the ground truth for the metrics.

        Frames without detection supervision contribute empty predictions. A temporal head adds
        which boxes were observed in the stream so far and the stream of every frame.

        Args:
            batch: Model inputs of the evaluation step.
            outputs: Raw outputs returned by :meth:`forward`.

        Returns:
            Eval output consumed by the detection and the tracking metrics.
        """
        det3d_mask = detection3d_frame_mask(detection3d_gt_batch(batch))
        predictions = empty_unsupervised_predictions(
            self.decode_outputs(batch, outputs).detection3d_predictions, det3d_mask
        )
        tracker = self.bbox_head.tracker
        return EvalOutput(
            detection3d=detection3d_eval_output(
                ModelPredictions(detection3d_predictions=predictions),
                batch,
                gt_observed=None if tracker is None else tracker.frame_observed,
                stream_ids=None if tracker is None else tracker.stream_ids,
            )
        )

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs
    ) -> ModelPredictions:
        """Decode the boxes of the batch for inference.

        Args:
            multi_task_batch_inputs: Model inputs of the prediction step, unused.
            outputs: Raw outputs returned by :meth:`forward`.

        Returns:
            The decoded boxes of every sample.
        """
        del multi_task_batch_inputs
        return self.bbox_head.decode_outputs(outputs.detection3d())

    def build_export_specs(
        self, multi_task_batch_inputs: ModelBatchInputs
    ) -> dict[str, ExportSpec]:
        """Build the ONNX export specification of the lidar graph.

        The ``sparse4d_lidar`` graph takes the voxels of one frame like ``bevfusion_lidar``,
        followed by the instance bank state of the last frame, and returns the outputs of the
        frame with the state of the next one.

        Args:
            multi_task_batch_inputs: Batched model inputs used to derive the export tensors.

        Returns:
            Ordered mapping of module name to export specification.

        Raises:
            NotImplementedError: If the detector has a camera branch, or no lidar branch.
        """
        if self.camera_network is not None or self.lidar_network is None:
            raise NotImplementedError(
                "The Sparse4D export covers the lidar only detector, the graph of the camera "
                "branch is not written yet."
            )
        export_model = deepcopy(self).eval()
        export_model.lidar_network.prepare_for_export()
        bbox_head = export_model.bbox_head.prepare_for_export()
        return {
            "sparse4d_lidar": build_sparse4d_lidar_export_spec(
                export_model.lidar_network, bbox_head, multi_task_batch_inputs
            )
        }


def _flagged(values: Sequence[torch.Tensor], flags: Sequence[bool]) -> list[torch.Tensor]:
    """Select the entries of the flagged samples from a per-sample list."""
    return [value for value, flagged in zip(values, flags, strict=True) if flagged]
