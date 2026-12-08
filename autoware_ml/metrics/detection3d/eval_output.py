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

"""Eval output builder shared by the 3D detection models.

Pairs the decoded predictions of a batch with the ground truth boxes and labels of every
sample, one :class:`~autoware_ml.metrics.eval_output.Detection3DEvalFrame` per sample.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.metrics.eval_output import Detection3DEvalFrame, Detection3DEvalOutput


def detection3d_eval_output(
    predictions: ModelPredictions,
    batch_inputs: ModelBatchInputs,
    gt_observed: Sequence[torch.Tensor] | None = None,
    stream_ids: torch.Tensor | None = None,
) -> Detection3DEvalOutput:
    """Pair the predictions of a batch with its ground truth for the detection suite.

    Args:
        predictions: Decoded predictions of the batch.
        batch_inputs: Batch inputs holding the ground truth boxes and labels.
        gt_observed: Mask per sample of the ground truth boxes a temporal model observed in
            the stream so far. None for a model that keeps no stream.
        stream_ids: Stream of every sample, as a temporal model numbers its streams. None for
            a model that keeps no stream.

    Returns:
        One frame per sample of the batch, padding samples flagged.
    """
    if predictions.detection3d_predictions is None:
        raise ValueError("The detection eval output requires 3D detection predictions.")

    gt_batch = batch_inputs.multi_task_gt_batch
    gt_detections = gt_batch.detection3d_gt_batch
    if gt_detections is None:
        raise ValueError("The detection eval output requires a 3D detection ground truth batch.")

    gt_boxes = gt_detections.valid_bboxes_3d()
    gt_labels = gt_detections.valid_labels_3d()
    gt_num_points = gt_detections.valid_bboxes_num_points()
    gt_instance_ids = gt_detections.valid_bboxes_instance_ids()
    num_frames = len(gt_boxes)
    if len(predictions.detection3d_predictions) != num_frames:
        raise ValueError(
            "The predictions must hold one entry per sample, got "
            f"{len(predictions.detection3d_predictions)} predictions for {num_frames} samples."
        )
    # Per frame metadata for the region and collision filters, when the dataset attached it.
    frame_meta_batch = gt_batch.frame_meta_batch
    if frame_meta_batch is not None and frame_meta_batch.ego2globals.shape[0] != num_frames:
        raise ValueError(
            f"The frame metadata carries {frame_meta_batch.ego2globals.shape[0]} ego2global "
            f"entries for {num_frames} samples, per-frame metadata must align one-to-one."
        )
    for name, per_frame in (("gt_observed", gt_observed), ("stream_ids", stream_ids)):
        if per_frame is not None and len(per_frame) != num_frames:
            raise ValueError(f"{name} holds {len(per_frame)} entries for {num_frames} samples.")
    # The projection of the cameras, as the model got it, for the camera filters.
    image_batch = batch_inputs.image_data
    if image_batch is None:
        image_batch = gt_batch.image_gt_batch
    if image_batch is not None and image_batch.lidar2images.shape[0] != num_frames:
        raise ValueError(
            f"The images carry {image_batch.lidar2images.shape[0]} samples for {num_frames} "
            "frames, the camera projections must align one-to-one."
        )

    def frame_meta(index: int) -> FrameMetaSample | None:
        """Metadata of one frame, with the projection of its cameras when it has images."""
        if frame_meta_batch is None:
            return None
        meta = frame_meta_batch.sample(index)
        if image_batch is None:
            return meta
        height, width = image_batch.images.shape[-2:]
        return meta._replace(
            lidar2images=image_batch.lidar2images[index], image_size=(int(height), int(width))
        )

    # A sample padding a streaming lane keeps its frame, since the metrics gather the frames
    # across the GPUs entry by entry; the suite leaves it out.
    padding = gt_batch.padding_mask.tolist()
    return Detection3DEvalOutput(
        frames=tuple(
            Detection3DEvalFrame(
                predictions=prediction,
                gt_boxes=gt_boxes[index],
                gt_labels=gt_labels[index],
                gt_num_points=gt_num_points[index],
                is_padding=bool(padding[index]),
                frame_meta=frame_meta(index),
                gt_instance_ids=gt_instance_ids[index],
                gt_observed=None if gt_observed is None else gt_observed[index].bool(),
                stream_id=None if stream_ids is None else int(stream_ids[index]),
            )
            for index, prediction in enumerate(predictions.detection3d_predictions)
        )
    )
