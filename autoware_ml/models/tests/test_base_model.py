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

"""Unit tests for the step and export contract of ``ModuleBaseModel``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar
import unittest
from unittest.mock import patch

import lightning as L
import pytest
import torch

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaBatch
from autoware_ml.dataclasses.batch.sample_batch import ModelGTBatch
from autoware_ml.dataclasses.geometry.point_clouds import PointCloudGTBatch
from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.datamodule.data_module import DataModule
from autoware_ml.datamodule.streaming_data_module import StreamingDataModule
from autoware_ml.metrics.base import MetricSuite
from autoware_ml.metrics.detection3d.box_counts import BoxCounts
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_mixin import MetricEvalMixin
from autoware_ml.metrics.tracking3d.mota import Mota
from autoware_ml.metrics.tracking3d.suite import TrackingMetricSuite
from autoware_ml.models.module_base_model import LogDictConfigs, ModuleBaseModel
from autoware_ml.preprocessing.data_preprocessor import DataPreprocessor
from autoware_ml.types.dataset import SplitType


class _PointSumModel(ModuleBaseModel):
    """Sum the points of the batch with one learned scale."""

    def __init__(
        self,
        optimizer_group_overrides: dict[str, dict[str, float]] | None = None,
        metric_suites: list[MetricSuite] | None = None,
    ) -> None:
        super().__init__(
            log_dict_configs=LogDictConfigs(prog_bar=False),
            data_preprocessor=DataPreprocessor(preprocessor_modules=[]),
            optimizer_group_overrides=optimizer_group_overrides,
            metric_suites=metric_suites,
        )
        self.scale = torch.nn.Parameter(torch.ones(()))

    def forward(self, multi_task_batch_inputs: ModelBatchInputs) -> torch.Tensor:
        point_batch = multi_task_batch_inputs.multi_task_gt_batch.point_cloud_gt_batch
        assert point_batch is not None
        return point_batch.points.sum() * self.scale

    def compute_metrics(
        self, multi_task_batch_inputs: ModelBatchInputs, multi_task_outputs: Any
    ) -> dict[str, Any]:
        del multi_task_batch_inputs
        return {"loss": multi_task_outputs}

    def decode_outputs(self, multi_task_batch_inputs: ModelBatchInputs, outputs: Any) -> Any:
        del multi_task_batch_inputs
        return outputs


class _BackboneHeadModel(_PointSumModel):
    """A model with a two-layer backbone and a head, for the optimizer groups."""

    def __init__(
        self, optimizer_group_overrides: dict[str, dict[str, float]] | None = None
    ) -> None:
        super().__init__(optimizer_group_overrides)
        self.backbone = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        self.head = torch.nn.Linear(2, 1)
        self.backbone[1].bias.requires_grad_(False)


class TestBuildOptimizerGroups(unittest.TestCase):
    """The optimizer groups follow the modules ``optimizer_group_overrides`` names."""

    def test_a_named_module_is_a_group_and_the_rest_is_the_default_group(self) -> None:
        """
        Input: overrides naming the first backbone layer and the head.
        Expected: a group per key in the order of the keys after ``default``, each holding the
        parameters of its module, and ``default`` holding the others that train.
        """
        model = _BackboneHeadModel({"backbone.0": {"lr": 0.1}, "head": {"lr": 0.2}})

        groups = model.build_optimizer_groups()

        self.assertEqual(list(groups), ["default", "backbone.0", "head"])
        self.assertEqual(
            [id(p) for p in groups["backbone.0"]], [id(p) for p in model.backbone[0].parameters()]
        )
        self.assertEqual([id(p) for p in groups["head"]], [id(p) for p in model.head.parameters()])
        # The scale and the weight of the second backbone layer, whose bias is frozen
        self.assertEqual(
            [id(p) for p in groups["default"]], [id(model.scale), id(model.backbone[1].weight)]
        )

    def test_a_model_without_named_modules_has_the_default_group_alone(self) -> None:
        """
        Input: a model without overrides and one that overrides ``default`` alone.
        Expected: one group, ``default``, holding every parameter that trains.
        """
        for overrides in (None, {"default": {"weight_decay": 0.0}}):
            with self.subTest(overrides=overrides):
                model = _BackboneHeadModel(overrides)

                groups = model.build_optimizer_groups()

                self.assertEqual(list(groups), ["default"])
                self.assertEqual(
                    len(groups["default"]),
                    len([p for p in model.parameters() if p.requires_grad]),
                )

    def test_an_unknown_or_an_overlapping_module_is_refused(self) -> None:
        """
        Input: overrides naming a module the model does not have, and overrides naming the
        backbone together with one of its layers.
        Expected: a ValueError naming the key for each.
        """
        unknown = _BackboneHeadModel({"neck": {"lr": 0.1}})
        overlapping = _BackboneHeadModel({"backbone": {"lr": 0.1}, "backbone.0": {"lr": 0.2}})

        with self.assertRaisesRegex(ValueError, "'neck', which is not a module"):
            unknown.build_optimizer_groups()
        with self.assertRaisesRegex(ValueError, "'backbone.0', whose parameters are already"):
            overlapping.build_optimizer_groups()


class _StreamingModel(_PointSumModel):
    """A model whose memory needs scene-contiguous batches."""

    requires_streaming: ClassVar[bool] = True


class _KeyFrameStreamingModel(_StreamingModel):
    """A streaming model whose losses skip the frames without annotations."""

    skips_unsupervised_frames: ClassVar[bool] = True


class _ForeignDataModule(L.LightningDataModule):
    """A Lightning datamodule from outside the framework that claims to stream."""

    streaming = True


def _without_sources(datamodule_type: type[DataModule]) -> DataModule:
    """An instance of a framework datamodule built without sources, which ``setup`` never reads."""
    return datamodule_type.__new__(datamodule_type)


def _attach_trainer(model: ModuleBaseModel, datamodule: object | None) -> None:
    """Attach a stand-in trainer carrying the given datamodule."""
    model.trainer = SimpleNamespace(datamodule=datamodule)


def _batch_inputs() -> ModelBatchInputs:
    points = PointCloudGTBatch(
        points=torch.ones(3, 4),
        batch_indices=torch.tensor([0, 0, 1], dtype=torch.int32),
        batch_size=2,
        timestamp_difference_dim=-1,
    )
    return ModelBatchInputs.from_gt_batch(
        ModelGTBatch(
            point_cloud_gt_batch=points,
            detection3d_gt_batch=None,
            segmentation3d_gt_batch=None,
            image_gt_batch=None,
            padding_mask=torch.zeros(2, dtype=torch.bool),
        )
    )


def test_step_runs_forward_on_the_batch_and_logs_the_sample_count() -> None:
    model = _PointSumModel()
    logged: dict[str, Any] = {}
    model.log_dict = lambda values, batch_size, **kwargs: logged.update(batch_size=batch_size)

    loss = model.training_step(_batch_inputs(), batch_idx=0)

    assert float(loss) == 12.0
    assert logged["batch_size"] == 2


def test_the_logged_batch_size_leaves_out_the_padding_samples() -> None:
    """
    Input: the two-sample batch with its second sample flagged as padding.
    Expected: a padding sample only keeps the ranks in step, so the step logs one sample.
    Check: the batch size handed to the logger.
    """
    model = _PointSumModel()
    logged: dict[str, Any] = {}
    model.log_dict = lambda values, batch_size, **kwargs: logged.update(batch_size=batch_size)
    batch = _batch_inputs()
    gt_batch = batch.multi_task_gt_batch._replace(padding_mask=torch.tensor([False, True]))

    model.training_step(ModelBatchInputs.from_gt_batch(gt_batch), batch_idx=0)

    assert logged["batch_size"] == 1


def test_model_without_an_export_fails_loudly() -> None:
    with pytest.raises(NotImplementedError, match="build_export_spec"):
        _PointSumModel().build_export_specs(_batch_inputs())


class TestDecodeDeployedOutputs(unittest.TestCase):
    """Unit tests for the default of ``decode_deployed_outputs()``."""

    def test_a_model_that_does_not_decode_its_deployed_outputs_says_so(self) -> None:
        """Test that the predictions of a deployed run need the model's own decoding.

        Input: a model that does not override ``decode_deployed_outputs()``.
        Expected: NotImplementedError that names the model class and the method.
        Check: the error message.
        """
        with self.assertRaisesRegex(
            NotImplementedError, "_PointSumModel does not implement decode_deployed_outputs"
        ):
            _PointSumModel().decode_deployed_outputs(_batch_inputs(), {})


def test_setup_accepts_a_streaming_datamodule_for_a_streaming_model() -> None:
    """
    Input: a streaming model set up with a StreamingDataModule.
    Expected: the StreamingDataModule serves the frames of every scene in time order to each
    batch position, which is all the memory of the model needs.
    Check: ``setup`` returns without raising.
    """
    model = _StreamingModel()
    _attach_trainer(model, _without_sources(StreamingDataModule))

    model.setup("fit")


@pytest.mark.parametrize(
    ("datamodule", "found"),
    [
        (_without_sources(DataModule), "DataModule"),
        (_ForeignDataModule(), "_ForeignDataModule"),
        (None, "no datamodule"),
    ],
    ids=["plain-datamodule", "foreign-datamodule", "bare-dataloaders"],
)
def test_setup_rejects_a_streaming_model_without_a_streaming_datamodule(
    datamodule: object | None, found: str
) -> None:
    """
    Input: a streaming model set up with the plain DataModule, with an outside Lightning
    datamodule that sets ``streaming = True``, and without a datamodule.
    Expected: ``setup`` refuses all three before any batch runs: only the StreamingDataModule
    type serves scene-contiguous frames, an attribute does not count.
    Check: a ValueError asking for a StreamingDataModule and naming what the trainer runs with.
    """
    model = _StreamingModel()
    _attach_trainer(model, datamodule)

    with pytest.raises(ValueError, match=f"use a StreamingDataModule, got {found}"):
        model.setup("fit")


def _with_key_frames(*key_frames: bool) -> ModelBatchInputs:
    """The two-sample batch whose frames carry the given key frame flags."""
    gt_batch = _batch_inputs().multi_task_gt_batch._replace(
        frame_meta_batch=FrameMetaBatch(
            ego2globals=torch.eye(4).repeat(2, 1, 1),
            scene_tokens=["scene", "scene"],
            timestamps=torch.tensor([0.0, 0.1], dtype=torch.float64),
            lanelet_map_paths=[None, None],
            key_frames=list(key_frames),
        )
    )
    return ModelBatchInputs.from_gt_batch(gt_batch)


class TestUnsupervisedFrames(unittest.TestCase):
    """A step over frames between key frames, which carry no annotations."""

    def test_a_step_takes_them_only_for_a_model_that_skips_them(self) -> None:
        """
        Input: a batch holding a frame between key frames, stepped by a model computing its
        losses on every frame and by one whose losses skip the unannotated frames.
        Expected: the frame carries no annotations, so only the second model takes it.
        Check: a ValueError for the first model, a loss for the second.
        """
        batch = _with_key_frames(True, False)
        model = _StreamingModel()
        model.log_dict = lambda values, batch_size, **kwargs: None
        with self.assertRaisesRegex(ValueError, "computes its losses on every frame"):
            model.validation_step(batch, batch_idx=0)

        model = _KeyFrameStreamingModel()
        model.log_dict = lambda values, batch_size, **kwargs: None
        model.validation_step(batch, batch_idx=0)
        model.validation_step(_with_key_frames(True, True), batch_idx=0)

    def test_a_test_run_on_them_is_refused_at_setup(self) -> None:
        """
        Input: a datamodule whose test source serves frames between key frames, set up for a
          test by a model computing its losses on every frame and by one whose losses skip the
          unannotated frames, and for fitting by the first model.
        Expected: the first model cannot test on such frames, so its test setup is refused
          before any record is read, the other setups pass.
        Check: a ValueError naming the source for the first test setup only.
        """
        datamodule = _without_sources(StreamingDataModule)
        datamodule.sources = {
            "streamed": SimpleNamespace(
                dataset=lambda split: object(),
                database=SimpleNamespace(
                    serves_non_key_frames=lambda split: split == SplitType.TEST
                ),
            )
        }
        model = _PointSumModel()
        _attach_trainer(model, datamodule)
        with self.assertRaisesRegex(ValueError, r"sources \['streamed'\] serve frames between"):
            model.setup("test")
        model.setup("fit")

        model = _KeyFrameStreamingModel()
        _attach_trainer(model, datamodule)
        model.setup("test")

    def test_the_logged_batch_size_counts_the_key_frames_only(self) -> None:
        """
        Input: batches of one key frame and one frame between key frames, of frames between key
        frames only, and of key frames only.
        Expected: the logged batch size counts the key frames, zero when there are none.
        Check: the supervised mask and the count of each batch.
        """
        cases = (((True, False), [True, False]), ((False, False), [False, False]))
        cases += (((True, True), [True, True]),)
        for key_frames, expected in cases:
            with self.subTest(key_frames=key_frames):
                gt_batch = _with_key_frames(*key_frames).multi_task_gt_batch
                self.assertEqual(gt_batch.supervised_mask().tolist(), expected)
                self.assertEqual(gt_batch.num_supervised_samples(), sum(expected))


def test_setup_ignores_the_datamodule_for_a_model_without_memory() -> None:
    """
    Input: a model without memory set up without a datamodule.
    Expected: only a model that sets ``requires_streaming`` needs a streaming datamodule, so the
    check is skipped.
    Check: ``setup`` returns without raising.
    """
    model = _PointSumModel()
    _attach_trainer(model, None)

    model.setup("fit")


class TestStreamsOfTheMetricSuites(unittest.TestCase):
    """A metric suite that follows streams needs them whatever the model."""

    def setUp(self) -> None:
        """Leave out the setup of the result files, which needs a trainer."""
        patcher = patch.object(MetricEvalMixin, "setup")
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def suites(stage: str) -> list[MetricSuite]:
        """A tracking suite and an observing detection suite at one stage."""
        return [
            TrackingMetricSuite(
                components=[Mota(stages=(stage,))],
                class_names=("car",),
                score_threshold=0.5,
                min_observed_points=1,
            ),
            Detection3DMetricSuite(
                components=[BoxCounts(stages=(stage,))],
                class_names=("car",),
                min_observed_points=1,
            ),
        ]

    def test_a_stage_without_streams_is_refused(self) -> None:
        """
        Input: a model without memory whose suites follow streams at one stage, on a plain
          datamodule and without one.
        Expected: the setup of every Lightning stage that runs them names the suites, the other
          stages pass.
        """
        for metric_stage, refused in (("val", ("fit", "validate")), ("test", ("test",))):
            model = _PointSumModel(metric_suites=self.suites(metric_stage))
            plain = _without_sources(DataModule)
            plain.sources = {}
            for datamodule, found in (
                (plain, "DataModule"),
                (None, "no datamodule"),
            ):
                _attach_trainer(model, datamodule)
                for stage in ("fit", "validate", "test", "predict"):
                    with self.subTest(metric_stage=metric_stage, stage=stage, found=found):
                        if stage not in refused:
                            model.setup(stage)
                            continue
                        with self.assertRaisesRegex(
                            ValueError, rf"\['track', 'det3d'\] follow .* got {found}"
                        ):
                            model.setup(stage)

    def test_a_streaming_datamodule_is_accepted(self) -> None:
        """
        Input: the same suites on a streaming datamodule.
        Expected: the setup passes.
        """
        model = _PointSumModel(metric_suites=self.suites("val"))
        _attach_trainer(model, _without_sources(StreamingDataModule))

        model.setup("fit")

    def test_a_detection_suite_that_observes_nothing_needs_no_streams(self) -> None:
        """
        Input: a detection suite without ``min_observed_points`` and no datamodule.
        Expected: the setup passes.
        """
        model = _PointSumModel(
            metric_suites=[Detection3DMetricSuite(components=[BoxCounts()], class_names=("car",))]
        )
        _attach_trainer(model, None)

        model.setup("fit")
