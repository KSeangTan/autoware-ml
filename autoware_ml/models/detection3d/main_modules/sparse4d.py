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

"""Camera Sparse4D detector.

The Sparse4D head needs scenario streams, see ``StreamingDataModule``, composed with
``/datamodule/streaming@datamodule: default_streaming_datamodule``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

import torch
from jaxtyping import Bool, Float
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
from autoware_ml.models.common.anchors import empty_anchors
from autoware_ml.models.detection2d.heads.focal2d import FocalHead2D
from autoware_ml.models.detection3d.heads.sparse4d.criterion import Sparse4DLosses
from autoware_ml.models.detection3d.heads.sparse4d.sparse4d_head import Sparse4DHead
from autoware_ml.models.detection3d.main_modules.sparse4ds.sparse4d_camera import Sparse4DCamera
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.models.multi.detection3d_frames import (
    detection3d_frame_mask,
    detection3d_gt_batch,
    empty_unsupervised_predictions,
)
from autoware_ml.ops.deformable_aggregation.image_deformable_aggregation import ImageFeatures
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor


class Sparse4DDetectionModel(ModuleBaseModel):
    """Compose the camera Sparse4D detector.

    The camera branch encodes the images of every camera into a feature pyramid. The decoder
    blocks of the Sparse4D head project the keypoints of their anchors into the cameras and
    sample the pyramid there, and the head carries the most confident instances from one frame
    of a scenario to the next.
    """

    # The instance bank and the tracker need lane-contiguous batches.
    requires_streaming: ClassVar[bool] = True
    skips_unsupervised_frames: ClassVar[bool] = True

    def __init__(
        self,
        data_preprocessor: DataPreprocessor,
        camera_network: Sparse4DCamera,
        bbox_head: Sparse4DHead,
        log_dict_configs: LogDictConfigs,
        auxiliary_2d_head: FocalHead2D | None = None,
        optimizer: Callable[..., Optimizer] | None = None,
        scheduler: Callable[[Optimizer], LRScheduler] | None = None,
        optimizer_group_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        scheduler_config: Mapping[str, Any] | None = None,
        metric_suites: Sequence[MetricSuite] | None = None,
    ) -> None:
        """Initialize the Sparse4D detector.

        Args:
            data_preprocessor: Preprocessor for the model inputs.
            camera_network: Camera branch returning the image pyramid the head samples.
            bbox_head: Sparse4D query head with the image settings of a camera head.
            log_dict_configs: Logging configuration for training and validation.
            auxiliary_2d_head: Optional auxiliary 2D head that supervises the image features in
                training, on the map of the camera branch at its stride; inference never runs
                it. Its classes are those of ``bbox_head``, in the same order.
            optimizer: Optimizer factory.
            scheduler: Scheduler factory.
            optimizer_group_overrides: Optimizer overrides keyed by optimizer group name, see
                :meth:`build_optimizer_groups`. ``{"img_backbone": {"lr_scale": 0.1}}`` trains
                the image backbone at a tenth of the learning rate of the optimizer.
            scheduler_config: Lightning scheduler metadata such as ``interval``.
            metric_suites: Detection metric suites accumulated during validation and test.

        Raises:
            ValueError: If ``bbox_head`` does not sample the strides of the camera branch, or
                if ``auxiliary_2d_head`` reads a stride the camera branch does not return or
                does not count the classes of ``bbox_head``.
        """
        super().__init__(
            data_preprocessor=data_preprocessor,
            optimizer=optimizer,
            scheduler=scheduler,
            optimizer_group_overrides=optimizer_group_overrides,
            scheduler_config=scheduler_config,
            metric_suites=metric_suites,
            log_dict_configs=log_dict_configs,
        )
        if bbox_head.image is None or bbox_head.image.strides != camera_network.feature_strides:
            sampled = None if bbox_head.image is None else bbox_head.image.strides
            raise ValueError(
                f"The camera branch returns the strides {camera_network.feature_strides} but "
                f"the head samples the image strides {sampled}."
            )
        if auxiliary_2d_head is not None:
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
        self.camera_network = camera_network
        self.bbox_head = bbox_head
        self.auxiliary_2d_head = auxiliary_2d_head

    def build_optimizer_groups(self) -> dict[str, list[torch.nn.Parameter]]:
        """Split the parameters into the image backbone, the image neck and the rest.

        A pretrained image backbone and neck usually train slower than the head, so each has a
        group of its own, ``img_backbone`` and ``img_neck``, for ``optimizer_group_overrides``
        to slow down.

        Returns:
            The trainable parameters of every group, ``default`` holding the rest of the model.
        """
        img_backbone = [p for p in self.camera_network.img_backbone.parameters() if p.requires_grad]
        img_neck = [p for p in self.camera_network.img_neck.parameters() if p.requires_grad]
        grouped = {id(p) for p in img_backbone + img_neck}
        default = [p for p in self.parameters() if p.requires_grad and id(p) not in grouped]
        return {"default": default, "img_backbone": img_backbone, "img_neck": img_neck}

    def reset_streams(self) -> None:
        """Forget the temporal state of every lane, so the next frame of a lane starts a stream.

        Lightning restores the training mode after validation by setting ``training`` on every
        module rather than calling ``train()``, so the phase hooks are the place to reset, not a
        ``train()`` override.
        """
        self.bbox_head.reset()

    def on_train_start(self) -> None:
        """Refuse to train from empty anchors.

        Raises:
            ValueError: If neither the weights, the checkpoint nor the AnchorFilling callback
                filled the anchors.
        """
        super().on_train_start()
        empty = empty_anchors(self)
        if empty:
            raise ValueError(
                f"The {empty} anchors are empty. Train with the AnchorFilling callback, or start "
                "from weights holding them."
            )

    def on_train_epoch_start(self) -> None:
        """Start new streams for the shuffled scenes of the epoch."""
        super().on_train_epoch_start()
        self.reset_streams()

    def on_validation_epoch_start(self) -> None:
        """Start new streams for the validation scenes, after the metrics are reset."""
        super().on_validation_epoch_start()
        self.reset_streams()

    def on_test_epoch_start(self) -> None:
        """Start new streams for the test scenes, after the metrics are reset."""
        super().on_test_epoch_start()
        self.reset_streams()

    def on_predict_epoch_start(self) -> None:
        """Start new streams for the predict scenes."""
        super().on_predict_epoch_start()
        self.reset_streams()

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> ModelOutputs:
        """Run the camera branch and the Sparse4D head on one batch of frames.

        The frame metadata places every frame of a stream for the temporal head, the boxes feed
        the denoising queries and their instance ids and point counts the tracks.

        Args:
            multi_task_batch_inputs: Model inputs with the images, the frame metadata and, to
                train or evaluate, the detection ground truth.

        Returns:
            The Sparse4D head outputs, with the auxiliary 2D outputs in training.

        Raises:
            ValueError: If the batch carries no frame metadata or no images.
        """
        frame_meta = multi_task_batch_inputs.multi_task_gt_batch.frame_meta_batch
        if frame_meta is None:
            raise ValueError("The Sparse4D head needs the frame metadata of every sample.")
        image_features = self._image_features(multi_task_batch_inputs, frame_meta)
        det3d_outputs = self.bbox_head(
            None,
            timestamps_seconds=frame_meta.timestamps,
            lidar2global=frame_meta.ego2globals,
            scene_tokens=frame_meta.scene_tokens,
            gt_detections=multi_task_batch_inputs.multi_task_gt_batch.detection3d_gt_batch,
            image_features=image_features,
        )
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

    def _image_features(
        self, multi_task_batch_inputs: ModelBatchInputs, frame_meta: FrameMetaBatch
    ) -> ImageFeatures:
        """Run the camera branch on the images of the batch.

        Args:
            multi_task_batch_inputs: Model inputs with the images and their calibration.
            frame_meta: Frame metadata of every sample.

        Returns:
            The image pyramid the head samples, with the projection of every camera.

        Raises:
            ValueError: If the batch carries no images.
        """
        image_data = multi_task_batch_inputs.image_data
        if image_data is None:
            raise ValueError("The Sparse4D camera branch needs the images in the model inputs.")
        # Call the module rather than its forward so module hooks see the branch
        return self.camera_network(
            image_batch=image_data.images,
            lidar2images=image_data.lidar2images,
            time_offsets=self._image_time_offsets(multi_task_batch_inputs, frame_meta),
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
    def _image_time_offsets(
        multi_task_batch_inputs: ModelBatchInputs, frame_meta: FrameMetaBatch
    ) -> Float[torch.Tensor, "batch_size num_cams"] | None:
        """Capture time of every image against the time of its frame.

        The cameras of a frame do not fire with the lidar, each one is some tens of milliseconds
        off it. The difference is taken in float64, where epoch seconds still resolve
        milliseconds, and served in float32.

        Args:
            multi_task_batch_inputs: Model inputs with the images.
            frame_meta: Frame metadata of every sample.

        Returns:
            The offsets ``(B, V)`` in seconds, positive for an image taken after the frame.
            None when the batch carries no image timestamps.
        """
        image_data = multi_task_batch_inputs.image_data
        if image_data is None or image_data.timestamps is None:
            return None
        image_timestamps = image_data.timestamps.to(torch.float64)
        frame_timestamps = frame_meta.timestamps.to(image_timestamps)
        return (image_timestamps - frame_timestamps[:, None]).float()

    def _supervised_mask(
        self, multi_task_batch_inputs: ModelBatchInputs
    ) -> Bool[torch.Tensor, " batch_size"]:
        """Frames with detection supervision: with boxes, on a key frame and padding no lane."""
        gt_detections = detection3d_gt_batch(multi_task_batch_inputs)
        return detection3d_frame_mask(
            gt_detections
        ) & multi_task_batch_inputs.multi_task_gt_batch.supervised_mask().to(
            gt_detections.gt_bboxes_3d.device
        )

    def compute_metrics(
        self, multi_task_batch_inputs: ModelBatchInputs, multi_task_outputs: ModelOutputs
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Compute the detection losses of one step over the supervised frames.

        Frames without ground-truth boxes and samples that only pad a streaming lane take no
        part in the loss. In training the auxiliary 2D head adds its ``loss_*2d`` terms over
        the same frames. The step values name the detection terms of the last layer only.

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
        supervised_mask = self._supervised_mask(multi_task_batch_inputs)
        det3d_losses = self._detection3d_losses(
            multi_task_batch_inputs, det3d_outputs, supervised_mask
        )
        auxiliary_losses: dict[str, Float[torch.Tensor, ""]] = {}
        if self.auxiliary_2d_head is not None and self.training:
            auxiliary_losses = self._auxiliary_2d_losses(
                multi_task_batch_inputs, det3d_outputs, supervised_mask
            )
        step_metrics = self._with_auxiliary(
            det3d_losses.named(last_layer_only=True), auxiliary_losses
        )
        self._log_step_metrics(step_metrics, multi_task_batch_inputs)
        return self._with_auxiliary(det3d_losses.named(), auxiliary_losses)

    @staticmethod
    def _with_auxiliary(
        det3d_losses: dict[str, Float[torch.Tensor, ""]],
        auxiliary_losses: Mapping[str, Float[torch.Tensor, ""]],
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Add the auxiliary 2D terms to the named detection losses and to their total."""
        metrics = dict(det3d_losses)
        metrics.update(auxiliary_losses)
        if auxiliary_losses:
            metrics["loss"] = det3d_losses["loss"] + sum(auxiliary_losses.values())
        return metrics

    def _detection3d_losses(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        det3d_outputs: Sparse4DHeadOutputs,
        supervised_mask: Bool[torch.Tensor, " batch_size"],
    ) -> Sparse4DLosses:
        """Compute the detection losses of the supervised frames.

        A batch without a supervised frame runs the same losses over no frame, so every step
        reports the same terms, as the epoch sync of the logged values across ranks needs.

        Args:
            multi_task_batch_inputs: Model inputs with the ground truth.
            det3d_outputs: Outputs of the head.
            supervised_mask: True for every frame with detection supervision.

        Returns:
            The detection losses of every decoder layer.
        """
        gt_detections = detection3d_gt_batch(multi_task_batch_inputs)
        lanes = supervised_mask.nonzero().flatten().tolist()
        return self.bbox_head.loss(
            det3d_outputs.select_samples(supervised_mask),
            [gt_detections.valid_bboxes_3d()[lane] for lane in lanes],
            [gt_detections.valid_labels_3d()[lane] for lane in lanes],
            [gt_detections.valid_bboxes_instance_ids()[lane] for lane in lanes],
            lanes,
        ).losses

    def _auxiliary_2d_losses(
        self,
        multi_task_batch_inputs: ModelBatchInputs,
        det3d_outputs: Sparse4DHeadOutputs,
        supervised_mask: Bool[torch.Tensor, " batch_size"],
    ) -> dict[str, Float[torch.Tensor, ""]]:
        """Compute the losses of the auxiliary 2D head over the frames with detection supervision.

        The 2D boxes are the projections of the 3D boxes, so a frame the 3D head does not
        supervise, one without boxes or one padding a streaming lane, is not a background
        frame for the 2D head either: its 2D boxes are left out and the tokens of its images
        get no classification and no heatmap weight.

        Args:
            multi_task_batch_inputs: Model inputs with the 2D boxes of every camera.
            det3d_outputs: Outputs of the head with the auxiliary 2D outputs.
            supervised_mask: True for every frame with detection supervision.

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
            det3d_outputs.auxiliary_2d, detection2d, padding_mask=~supervised_mask
        )

    def _log_step_metrics(
        self,
        metrics: Mapping[str, Float[torch.Tensor, ""]],
        multi_task_batch_inputs: ModelBatchInputs,
    ) -> None:
        """Log the per-step values of rank 0 in training, to watch the convergence in an epoch.

        Args:
            metrics: Step values to log.
            multi_task_batch_inputs: Model inputs of the step.
        """
        if not self.training:
            return
        self.log_dict(
            {f"train_step/{name}": value.detach() for name, value in metrics.items()},
            on_step=True,
            on_epoch=False,
            batch_size=self.get_log_batch_size(multi_task_batch_inputs),
        )

    def build_eval_output(self, batch: ModelBatchInputs, outputs: ModelOutputs) -> EvalOutput:
        """Decode the detections and pair them with the ground truth for the metrics.

        Frames without detection supervision contribute empty predictions.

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
        return EvalOutput(
            detection3d=detection3d_eval_output(
                ModelPredictions(detection3d_predictions=predictions), batch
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
