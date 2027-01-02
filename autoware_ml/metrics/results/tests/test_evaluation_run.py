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

"""Tests of whole evaluations through result files, on several processes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import lightning as L
import pyarrow.parquet as pq
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.detection3d.box_counts import BoxCounts
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_mixin import MetricEvalMixin
from autoware_ml.metrics.eval_output import Detection3DEvalFrame, EvalOutput
from autoware_ml.metrics.report import MetricKey
from autoware_ml.metrics.results.config import EvaluationConfig
from autoware_ml.metrics.results.rank_exchange import RankExchange
from autoware_ml.metrics.results.recorder import ResultRecorder
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    evaluation_tables,
    frame_meta,
    prediction,
)
from autoware_ml.utils.tests.distributed_fixtures import GLOO_AVAILABLE, spawn_gloo_workers

_NUM_FRAMES = 13
_MAP_KEY = "val/det3d/mAP"


def _frame(frame_id: int, error: float) -> Detection3DEvalFrame:
    """A frame with three boxes, each predicted with an error that grows with the frame."""
    boxes = torch.zeros((3, 9))
    boxes[:, 0] = torch.tensor([-20.0, 0.0, 20.0])
    boxes[:, 3:6] = torch.tensor([4.0, 2.0, 1.5])
    labels = torch.tensor([0, 1, frame_id % 2])
    predicted = boxes.clone()
    predicted[:, 1] = error * (frame_id + torch.arange(3)) / _NUM_FRAMES
    scores = torch.tensor([0.9, 0.5, 0.5])
    return detection_frame(
        prediction(predicted, scores, labels),
        boxes,
        labels,
        meta=frame_meta(None, scene_token=f"scene_{frame_id // 5}"),
        frame_id=frame_id,
    )


def _suite() -> Detection3DMetricSuite:
    return Detection3DMetricSuite(
        components=[BoxCounts(), MeanAP()], class_names=("car", "pedestrian"), ranges=()
    )


def _in_memory_map(error: float) -> float:
    """The mAP of the split computed in one process without files."""
    suite = _suite()
    suite.bind_stage(EvalStage.VAL)
    suite.update(detection_eval_output([_frame(index, error) for index in range(_NUM_FRAMES)]))
    return suite.result(EvalStage.VAL).metric_value(MetricKey(name="mAP"))


def _record(rank: int, world_size: int, directory: str, expected_map: float) -> None:
    """Evaluate the frames of one rank and compare the metrics it is handed."""
    case = unittest.TestCase()
    suite = _suite()
    suite.bind_stage(EvalStage.VAL)
    config = EvaluationConfig(box_table_stages=[EvalStage.VAL])
    recorder = ResultRecorder(
        Path(directory),
        EvalStage.VAL,
        [suite],
        evaluation_tables(suite, EvalStage.VAL, config),
        RankExchange(config.sync_timeout),
        stream_continuity=None,
    )
    for frame_id in range(rank, _NUM_FRAMES, world_size):
        eval_output = detection_eval_output([_frame(frame_id, 4.0)])
        recorder.update(eval_output)
        suite.update(eval_output)
    reports = recorder.reports(epoch=0, global_step=0, num_expected_frames=_NUM_FRAMES)
    case.assertEqual(reports["det3d"].metric_value(MetricKey(name="mAP")), expected_map)


def _record_without_a_frame(rank: int, world_size: int, directory: str) -> None:
    """Every rank stops when rank 1 lost one of its frames."""
    case = unittest.TestCase()
    suite = _suite()
    suite.bind_stage(EvalStage.VAL)
    config = EvaluationConfig(box_table_stages=())
    recorder = ResultRecorder(
        Path(directory),
        EvalStage.VAL,
        [suite],
        evaluation_tables(suite, EvalStage.VAL, config),
        RankExchange(config.sync_timeout),
        stream_continuity=None,
    )
    frame_ids = list(range(rank, _NUM_FRAMES, world_size))
    for frame_id in frame_ids[:-1] if rank == 1 else frame_ids:
        eval_output = detection_eval_output([_frame(frame_id, 4.0)])
        recorder.update(eval_output)
        suite.update(eval_output)
    with case.assertRaisesRegex((ValueError, RuntimeError), "12 of the 13 frames"):
        recorder.reports(epoch=0, global_step=0, num_expected_frames=_NUM_FRAMES)


@unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
class TestRecorderOnSeveralRanks(unittest.TestCase):
    """The ranks write their files at the same time and get the same metrics."""

    def setUp(self) -> None:
        """Create the folder the ranks share."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_every_rank_gets_the_metrics_of_the_split(self) -> None:
        """
        Input: 13 frames on 2 and on 8 ranks, box tables asked for.
        Expected: every rank gets the mAP of a single process without files, and every predicted
            box is in the box tables once.
        """
        expected = _in_memory_map(4.0)
        for world_size in (2, 8):
            with self.subTest(world_size=world_size):
                folder = self.directory / str(world_size)
                spawn_gloo_workers(_record, str(folder), expected, world_size=world_size)
                for table in ("bbox_predictions", "bbox_gt"):
                    paths = sorted(folder.glob(f"{table}_val_rank_*.parquet"))
                    self.assertEqual(len(paths), world_size)
                    num_rows = sum(pq.read_metadata(path).num_rows for path in paths)
                    self.assertEqual(num_rows, 3 * _NUM_FRAMES)

    def test_missing_frame_stops_every_rank(self) -> None:
        """
        Input: two ranks of which one skips a frame.
        Expected: both raise with the number of missing frames.
        """
        spawn_gloo_workers(_record_without_a_frame, str(self.directory), world_size=2)


class _Model(MetricEvalMixin, L.LightningModule):
    """Trains one weight and predicts boxes whose error depends on the epoch."""

    requires_streaming = False
    # The second of the three epochs is the best one
    ERRORS = (6.0, 1.0, 4.0)

    def __init__(self) -> None:
        super().__init__(metric_suites=[_suite()])
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """A loss that reads the weight."""
        return (self.weight * batch).sum()

    def validation_step(self, batch: torch.Tensor, batch_idx: int) -> torch.Tensor:
        """The frame ids are the output."""
        return batch

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Plain SGD."""
        return torch.optim.SGD(self.parameters(), lr=0.01)

    def decode_outputs(self, multi_task_batch_inputs, outputs):
        """The frame ids again, ``build_eval_output`` makes the boxes."""
        return outputs

    def build_eval_output(self, batch, predictions) -> EvalOutput:
        """The boxes of the frames in the batch."""
        error = self.ERRORS[self.current_epoch]
        return detection_eval_output([_frame(int(index), error) for index in predictions])


class TestTraining(unittest.TestCase):
    """A training run with Lightning, its samplers and its checkpoint callback."""

    def fit(self, devices: int, num_eval_workers: int = 0) -> None:
        """Train three epochs and check the metrics, the checkpoint and the files left."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = ModelCheckpoint(
                dirpath=root / "checkpoints",
                filename="best",
                monitor=_MAP_KEY,
                mode="max",
                enable_version_counter=False,
                save_on_train_epoch_end=False,
            )
            trainer = L.Trainer(
                default_root_dir=root,
                accelerator="cpu",
                devices=devices,
                strategy="auto" if devices == 1 else "ddp_spawn",
                max_epochs=3,
                callbacks=[checkpoint],
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            model = _Model()
            model.evaluation_config = EvaluationConfig(num_eval_workers=num_eval_workers)
            trainer.fit(
                model,
                DataLoader(torch.arange(4.0), batch_size=1),
                DataLoader(torch.arange(_NUM_FRAMES), batch_size=2),
            )
            steps_per_epoch = 4 // devices
            self.assertAlmostEqual(
                trainer.callback_metrics[_MAP_KEY].item(), _in_memory_map(4.0), places=6
            )
            saved = torch.load(root / "checkpoints" / "best.ckpt", weights_only=False)
            self.assertEqual(saved["global_step"], 2 * steps_per_epoch)
            validations = sorted(path.name for path in (root / "eval").glob("val_step_*"))
            self.assertEqual(
                validations, sorted(f"val_step_{epoch * steps_per_epoch}" for epoch in (2, 3))
            )
            best = json.loads((root / "eval" / "best.json").read_text())
            self.assertIn(f"val_step_{2 * steps_per_epoch}", best.values())
            markers = list((root / "eval" / validations[0]).glob("rank_*.json"))
            self.assertEqual(len(markers), devices)

    def test_fit_in_one_process(self) -> None:
        """
        Input: three epochs of which the second predicts best.
        Expected: the logged mAP equals the in-memory one, ``best.ckpt`` holds the second epoch,
            and the files of the second and the last validation are left.
        """
        self.fit(devices=1)

    @unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
    def test_fit_on_two_processes(self) -> None:
        """
        Input: the same training on two processes, whose sampler repeats one of the 13 frames.
        Expected: the same metrics as in one process, the repeated frame counts once.
        """
        self.fit(devices=2)

    @unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
    def test_fit_with_workers_on_two_processes(self) -> None:
        """
        Input: the same training on two processes with two workers each.
        Expected: the same metrics as in one process.
        """
        self.fit(devices=2, num_eval_workers=2)

    def test_best_checkpoint_saved_after_the_cleanup_is_refused(self) -> None:
        """
        Input: a best checkpoint callback that leaves it to Lightning when to save.
        Expected: an error before training, its save would come after the cleanup.
        """
        with tempfile.TemporaryDirectory() as directory:
            trainer = L.Trainer(
                default_root_dir=directory,
                accelerator="cpu",
                max_epochs=1,
                callbacks=[ModelCheckpoint(dirpath=directory, monitor=_MAP_KEY)],
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            with self.assertRaisesRegex(ValueError, "save_on_train_epoch_end: false"):
                trainer.fit(
                    _Model(),
                    DataLoader(torch.arange(4.0), batch_size=1),
                    DataLoader(torch.arange(_NUM_FRAMES), batch_size=2),
                )


if __name__ == "__main__":
    unittest.main()
