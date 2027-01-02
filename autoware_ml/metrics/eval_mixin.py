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

"""Metric lifecycle for models.

``MetricEvalMixin`` is mixed into ``BaseModel`` and drives the validation and
test metric lifecycle for a list of
:class:`~autoware_ml.metrics.results.suite.StoredResultSuite` objects. The mixin decodes the raw
outputs of a batch with the model's ``decode_outputs`` and pairs the predictions with the ground
truth in ``build_eval_output``, which gives the typed
:class:`~autoware_ml.metrics.eval_output.EvalOutput`. It checks every suite's requirements
against the first batch, resets each suite at epoch start, calls ``update`` per batch and logs the
metrics at epoch end under ``{split}/{prefix}/{key}``.

Each suite is cloned per stage and registered as a submodule, so Lightning moves
its state to the right device.

The metrics go through a :class:`~autoware_ml.metrics.results.recorder.ResultRecorder`: every rank
writes the results of its own frames, rank 0 computes the metrics from the files and hands them to
every rank.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import torch.nn as nn
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.trainer.states import TrainerFn
from torch.utils.data import DataLoader

from autoware_ml.dataclasses.models.model_batch_inputs import ModelBatchInputs
from autoware_ml.dataclasses.models.model_outputs import ModelOutputs
from autoware_ml.dataclasses.models.model_predictions import ModelPredictions
from autoware_ml.metrics.base import EvalStage, MetricSuite
from autoware_ml.metrics.detection3d.eval_output import detection3d_eval_output
from autoware_ml.metrics.detection3d.schemas import BoxGroundTruthTable, BoxPredictionsTable
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.segmentation3d.eval_output import segmentation3d_eval_output
from autoware_ml.metrics.segmentation3d.schemas import SegmentationPointsTable
from autoware_ml.metrics.segmentation3d.stored_suite import StoredSegmentationSuite
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.results.config import EvaluationConfig, ValidationFileRetention
from autoware_ml.metrics.results.rank_exchange import RankExchange
from autoware_ml.metrics.results.recorder import ResultRecorder
from autoware_ml.metrics.results.schemas import FramesTable, ResultTable
from autoware_ml.metrics.results.suite import StoredResultSuite
from autoware_ml.models.detection3d.task_modules.streaming import StreamContinuity

logger = logging.getLogger(__name__)


def resolve_metric_suites(
    metric_suites: Sequence[MetricSuite] | None, metrics: Sequence[MetricSuite] | None
) -> Sequence[MetricSuite] | None:
    """The metric suites a model was given, under their name or the deprecated one.

    ``metrics`` is a deprecated alias of ``metric_suites``; it logs a warning so a
    config that still uses it shows up in the run's output.

    Args:
        metric_suites: Suites under their current name.
        metrics: Suites under the deprecated name.

    Returns:
        Whichever of the two was given, ``None`` when neither was.

    Raises:
        ValueError: If both were given.
    """
    if metrics is None:
        return metric_suites
    if metric_suites is not None:
        raise ValueError(
            "Got metric suites as both `metric_suites` and `metrics`. Pass them as "
            "`metric_suites` only, `metrics` is its deprecated name."
        )
    logger.warning(
        "Passing metric suites as `metrics` is deprecated, pass them as `metric_suites` "
        "(in a model config: `metric_suites: ${metric_suites}`)."
    )
    return metrics


class MetricEvalMixin:
    """Owns the metric suites and the validation/test epoch lifecycle.

    Attributes:
        evaluation_config: Settings of the result files and of the wait between the ranks. The
            entrypoints set it from the ``evaluation`` config node before the trainer starts.
    """

    # Folder of the result files under the root directory of the trainer
    RESULTS_FOLDER: ClassVar[str] = "eval"
    # File in that folder naming the validation behind every best checkpoint
    _BEST_VALIDATIONS_FILE: ClassVar[str] = "best.json"
    # The folders of a test run do not match, so they are never deleted
    _VALIDATION_FOLDER: ClassVar[re.Pattern[str]] = re.compile(r"(val|sanity)_step_\d+")

    def __init__(
        self,
        *args: Any,
        metric_suites: Sequence[MetricSuite] | None = None,
        metrics: Sequence[MetricSuite] | None = None,
        **kwargs: Any,
    ) -> None:
        """Clone the metric suites per stage and register them as submodules.

        Args:
            metric_suites: Suites attached from config. Empty means only losses are
                logged.
            metrics: Deprecated name of ``metric_suites``, still accepted with a logged
                warning.
            *args: Positional arguments forwarded to the next base.
            **kwargs: Keyword arguments forwarded to the next base.

        Raises:
            TypeError: If a suite writes no result files.
            ValueError: If a suite has no prefix, or two share one.
        """
        super().__init__(*args, **kwargs)
        self.evaluation_config = EvaluationConfig()
        self._rank_exchange: RankExchange | None = None
        self._results_root: Path | None = None
        self._recorder: ResultRecorder | None = None
        metric_suites = resolve_metric_suites(metric_suites, metrics)
        prototypes = list(metric_suites) if metric_suites else []
        for suite in prototypes:
            if not isinstance(suite, StoredResultSuite):
                raise TypeError(
                    f"{type(suite).__name__} writes no result files, which an evaluation computes "
                    "its metrics from. Derive it from StoredResultSuite."
                )
            if not suite.prefix:
                raise ValueError(
                    f"{type(suite).__name__} has an empty prefix, every suite attached "
                    "to a model needs one so its log keys are namespaced."
                )
        prefixes = [suite.prefix for suite in prototypes]
        duplicates = sorted({prefix for prefix in prefixes if prefixes.count(prefix) > 1})
        if duplicates:
            raise ValueError(
                f"Two suites share the prefix(es) {duplicates}, their keys would merge "
                "into one namespace. Set a distinct prefix per suite."
            )
        # A suite is cloned only for stages it actually reports at, so a heavy
        # test-only suite (and its deep-copied providers) never exists at val.
        self._suites_by_stage = nn.ModuleDict(
            {
                stage.value: nn.ModuleList(
                    [
                        self._stage_clone(suite, stage)
                        for suite in prototypes
                        if suite.runs_at(stage)
                    ]
                )
                for stage in (EvalStage.VAL, EvalStage.TEST)
            }
        )

    @staticmethod
    def _stage_clone(suite: StoredResultSuite, stage: EvalStage) -> StoredResultSuite:
        clone = suite.clone()
        clone.bind_stage(stage)
        return clone

    @property
    def stream_continuity(self) -> StreamContinuity:
        """Rule by which the model keeps its memory from one frame of a batch position to the next.

        The metrics start a new stream where the model forgets its memory. The default keeps it
        within a scene whatever the gap in time, override it in a model whose memory ends
        earlier.
        """
        return StreamContinuity()

    def decode_outputs(
        self, multi_task_batch_inputs: ModelBatchInputs, outputs: ModelOutputs
    ) -> ModelPredictions:
        """Convert the raw outputs of a batch into the predictions the metrics score.

        Declared here because the evaluation step calls it. ``ModuleBaseModel`` declares it
        abstract, so only a class that mixes this one in without ``ModuleBaseModel`` gets this
        version.

        Args:
            multi_task_batch_inputs: Batch the outputs were computed from.
            outputs: Raw outputs of the model's ``forward()``.

        Returns:
            Task-level predictions.

        Raises:
            NotImplementedError: If the model does not implement it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement decode_outputs() to evaluate its outputs."
        )

    def build_eval_output(
        self, batch: ModelBatchInputs, predictions: ModelPredictions
    ) -> EvalOutput:
        """Pair the predictions of a batch with its ground truth for the metric suites.

        The default pairs the 3D detection and the 3D segmentation predictions the model
        decoded, each with the ground truth of its task, which the batch has to carry for
        every task the model predicts. Override in a model whose evaluation differs from its
        predictions, such as one that scores a task on the annotated frames only.

        Args:
            batch: Model inputs as fed to the model.
            predictions: Predictions :meth:`decode_outputs` gave for the batch.

        Returns:
            The eval output the attached metric suites read.
        """
        return EvalOutput(
            detection3d=(
                None
                if predictions.detection3d_predictions is None
                else detection3d_eval_output(predictions, batch)
            ),
            segmentation3d=(
                None
                if predictions.segmentation3d_predictions is None
                else segmentation3d_eval_output(predictions, batch)
            ),
        )

    def _stage_suites(self, stage: EvalStage) -> nn.ModuleList:
        return self._suites_by_stage[stage.value]

    def setup(self, stage: str) -> None:
        """Agree with the other ranks on the folder of the result files.

        The process group of the evaluation is created here because every rank has to do so at the
        same point, and every rank passes the setup of the trainer.

        Args:
            stage: Lightning stage being set up.
        """
        super().setup(stage)
        if stage == "fit" and self._result_tables(EvalStage.VAL):
            self._check_best_checkpoint_callbacks()
        if any(self._result_tables(stage) for stage in EvalStage) and self._rank_exchange is None:
            self._rank_exchange = RankExchange(self.evaluation_config.sync_timeout)
            # The root directory can hold the start time of the process, which differs by rank
            root = str(Path(self.trainer.default_root_dir) / self.RESULTS_FOLDER)
            self._results_root = Path(self._rank_exchange.on_rank_zero(lambda: root))

    def _monitoring_checkpoints(self) -> list[ModelCheckpoint]:
        """Callbacks that save the best checkpoint by a metric."""
        return [
            callback
            for callback in self.trainer.checkpoint_callbacks
            if isinstance(callback, ModelCheckpoint) and callback.monitor is not None
        ]

    def _check_best_checkpoint_callbacks(self) -> None:
        """Refuse a best checkpoint saved after the files of its validation may be gone.

        Raises:
            ValueError: If such a callback may save at the end of the training epoch.
        """
        if self.evaluation_config.keep_validation_files is ValidationFileRetention.ALL:
            return
        for callback in self._monitoring_checkpoints():
            # Lightning exposes the setting nowhere else. None lets it decide, mostly for the
            # end of the training epoch.
            if callback._save_on_train_epoch_end is not False:
                raise ValueError(
                    f"The ModelCheckpoint that monitors {callback.monitor!r} can save after the "
                    "validation files were cleaned up, which would delete the files of the best "
                    "validation. Set save_on_train_epoch_end: false on it, or "
                    "evaluation.keep_validation_files: all."
                )

    def _result_tables(self, stage: EvalStage) -> Sequence[ResultTable]:
        """Tables the evaluation of a stage writes.

        Args:
            stage: Evaluation stage.

        Returns:
            The tables, each once with the columns of every suite, none when the stage has no suite.
        """
        suites = self._stage_suites(stage)
        if not len(suites):
            return []
        writes_boxes = stage in self.evaluation_config.box_table_stages
        tables: list[ResultTable] = [
            table for suite in suites for table in suite.result_tables(writes_boxes)
        ]
        if writes_boxes and any(isinstance(suite, Detection3DMetricSuite) for suite in suites):
            tables += [BoxPredictionsTable(), BoxGroundTruthTable()]
        if (
            writes_boxes
            and self.evaluation_config.point_table_scenes
            and any(isinstance(suite, StoredSegmentationSuite) for suite in suites)
        ):
            tables.append(SegmentationPointsTable())
        merged: dict[type[ResultTable], ResultTable] = {FramesTable: FramesTable()}
        for table in tables:
            known = merged.get(type(table))
            merged[type(table)] = table if known is None else known.merge(table)
        return list(merged.values())

    def _start_evaluation(self, stage: EvalStage) -> None:
        """Reset the suites of a stage and open the result files of this rank."""
        suites = self._stage_suites(stage)
        continuity = self.stream_continuity
        for suite in suites:
            suite.reset()
            if suite.observer is not None:
                suite.observer.follow_model(continuity)
        tables = self._result_tables(stage)
        self._recorder = None
        if not tables:
            return
        if self._rank_exchange is None or self._results_root is None:
            raise RuntimeError("setup() has to run before an evaluation writes result files.")
        name = "sanity" if self.trainer.sanity_checking else stage.value
        self._recorder = ResultRecorder(
            directory=self._results_root / f"{name}_step_{self.trainer.global_step}",
            stage=stage,
            suites=suites,
            tables=tables,
            exchange=self._rank_exchange,
            stream_continuity=(
                continuity
                if self.requires_streaming or any(suite.requires_streaming for suite in suites)
                else None
            ),
            point_table_scenes=self.evaluation_config.point_table_scenes,
            num_eval_workers=self.evaluation_config.num_eval_workers,
        )

    def on_validation_epoch_start(self) -> None:
        """Start the validation metrics of a fresh epoch."""
        self._start_evaluation(EvalStage.VAL)

    def on_test_epoch_start(self) -> None:
        """Start the test metrics of a fresh epoch."""
        self._start_evaluation(EvalStage.TEST)

    def on_validation_batch_end(
        self, outputs: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """Accumulate one validation batch into every suite.

        Args:
            outputs: Raw forward outputs of the batch.
            batch: Collated batch as fed to the model.
            batch_idx: Batch index within the epoch.
            dataloader_idx: Dataloader index, part of the Lightning signature.
        """
        self._update_metrics(EvalStage.VAL, outputs, batch, batch_idx)

    def on_test_batch_end(
        self, outputs: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """Accumulate one test batch into every suite.

        Args:
            outputs: Raw forward outputs of the batch.
            batch: Collated batch as fed to the model.
            batch_idx: Batch index within the epoch.
            dataloader_idx: Dataloader index, part of the Lightning signature.
        """
        self._update_metrics(EvalStage.TEST, outputs, batch, batch_idx)

    def on_validation_epoch_end(self) -> None:
        """Compute and log the validation metrics."""
        self._log_metrics(EvalStage.VAL)

    def on_test_epoch_end(self) -> None:
        """Compute and log the test metrics."""
        self._log_metrics(EvalStage.TEST)

    def _update_metrics(self, stage: EvalStage, outputs: Any, batch: Any, batch_idx: int) -> None:
        suites = self._stage_suites(stage)
        if not len(suites):
            return
        raw_outputs = (
            outputs["model_outputs"]
            if isinstance(outputs, Mapping) and "model_outputs" in outputs
            else outputs
        )
        eval_output = self.build_eval_output(batch, self.decode_outputs(batch, raw_outputs))
        if batch_idx == 0:
            self._check_requirements(list(suites), eval_output)
        if self._recorder is not None:
            self._recorder.update(eval_output)
        for suite in suites:
            suite.update(eval_output)

    def _check_requirements(self, suites: list[MetricSuite], eval_output: EvalOutput) -> None:
        for suite in suites:
            missing = suite.requirements().check_requirements(eval_output)
            if missing:
                raise ValueError(
                    f"Suite {type(suite).__name__!r} needs {list(missing)}, found neither in the "
                    f"predictions of {type(self).__name__} nor in the batch."
                )

    def _log_metrics(self, stage: EvalStage) -> None:
        if self._recorder is None:
            return
        suite_reports = self._recorder.reports(
            epoch=self.trainer.current_epoch,
            global_step=self.trainer.global_step,
            num_expected_frames=self._num_expected_frames(stage),
        )
        report = MetricReport()
        for prefix, suite_report in suite_reports.items():
            report.merge(suite_report, prefix=prefix)
        if not len(report):
            return
        # Values are already global and identical on every rank, so no sync_dist.
        self.log_dict(report.to_log_dict(stage.value), on_step=False, on_epoch=True, logger=True)

    def _num_expected_frames(self, stage: EvalStage) -> int | None:
        """Frames of the evaluated split, ``None`` when the trainer runs some batches only.

        Args:
            stage: Evaluation stage.

        Returns:
            The number of frames.

        Raises:
            ValueError: If the stage has several dataloaders, whose frame ids would collide.
        """
        trainer = self.trainer
        if stage is EvalStage.TEST:
            loaders, num_batches = trainer.test_dataloaders, trainer.num_test_batches
        elif trainer.sanity_checking:
            return None
        else:
            loaders, num_batches = trainer.val_dataloaders, trainer.num_val_batches
        if len(num_batches) != 1:
            raise ValueError(
                f"The result files hold one split, the trainer runs {len(num_batches)} "
                f"{stage.value} dataloaders. Join their datasets into one."
            )
        loader: DataLoader = loaders[0] if isinstance(loaders, Sequence) else loaders
        return len(loader.dataset) if num_batches[0] == len(loader) else None

    def on_validation_end(self) -> None:
        """Delete the files of validations nobody needs any more.

        The checkpoint callbacks have saved by now, so it is known whether this validation is the
        best one.
        """
        trainer = self.trainer
        if (
            self._recorder is None
            or trainer.state.fn != TrainerFn.FITTING
            or trainer.sanity_checking
            or not trainer.is_global_zero
            or self.evaluation_config.keep_validation_files is ValidationFileRetention.ALL
        ):
            return
        selected_by = [
            callback.state_key
            for callback in self._monitoring_checkpoints()
            # Lightning exposes the step of the last save nowhere else
            if callback._last_global_step_saved == trainer.global_step
            and callback.current_score == callback.best_model_score
        ]
        self._prune_validation_folders(self._recorder.directory, selected_by)

    def _prune_validation_folders(self, latest: Path, selected_by: Sequence[str]) -> None:
        """Delete the validation folders except the latest and the ones behind a best checkpoint.

        The folder of every best checkpoint is noted in ``best.json``, so a resumed run keeps it
        too.

        Args:
            latest: Folder of the validation that just finished, next to those of the run.
            selected_by: Checkpoint callbacks that saved this validation as their best one.
        """
        best_file = latest.parent / self._BEST_VALIDATIONS_FILE
        best: dict[str, str] = json.loads(best_file.read_text()) if best_file.exists() else {}
        if selected_by:
            best.update(dict.fromkeys(selected_by, latest.name))
            temporary_file = best_file.with_name(f".{best_file.name}.tmp")
            temporary_file.write_text(json.dumps(best, indent=2) + "\n")
            temporary_file.rename(best_file)
        kept = {latest.name} | set(best.values())
        for folder in sorted(latest.parent.iterdir()):
            if (
                folder.is_dir()
                and self._VALIDATION_FOLDER.fullmatch(folder.name)
                and folder.name not in kept
            ):
                logger.info("Deleting the validation files in %s.", folder)
                shutil.rmtree(folder)
