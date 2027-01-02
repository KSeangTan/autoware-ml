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


"""Tests that the tracking metrics of the result files equal those of the frames in memory."""

from __future__ import annotations

import math
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

import lightning as L
import numpy as np
import pyarrow.parquet as pq
import torch

from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.metrics.base import EvalStage, Metric
from autoware_ml.metrics.class_catalog import Detection3DClassTable
from autoware_ml.metrics.detection3d.box_counts import BoxCounts
from autoware_ml.metrics.detection3d.schemas import BoxGroundTruthTable
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_mixin import MetricEvalMixin
from autoware_ml.metrics.eval_output import Detection3DEvalFrame
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.results.config import EvaluationConfig
from autoware_ml.metrics.results.rank_exchange import RankExchange
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.recorder import ResultRecorder
from autoware_ml.metrics.results.schemas import FramesTable, ResultTable
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    evaluation_tables,
    evaluation_trainer,
    frame_meta,
)
from autoware_ml.metrics.tracking3d.hota import Hota
from autoware_ml.metrics.tracking3d.idf1 import Idf1
from autoware_ml.metrics.tracking3d.mota import Mota
from autoware_ml.metrics.tracking3d.results import TrackingMetric
from autoware_ml.metrics.tracking3d.schemas import TrackingCountsTable, TrackingMatchesTable
from autoware_ml.metrics.tracking3d.suite import TrackingMetricSuite
from autoware_ml.models.detection3d.task_modules.streaming import StreamContinuity
from autoware_ml.utils.tests.distributed_fixtures import GLOO_AVAILABLE, spawn_gloo_workers

_CLASS_NAMES = ("car", "pedestrian")
_CLASS_TABLE = Detection3DClassTable.from_catalog(
    {
        "car": {"group": "grouped_vehicle", "max_distance": 40.0, "motion_model": "wheeled"},
        "pedestrian": {"group": "grouped_vru", "max_distance": 30.0, "motion_model": "static"},
    },
    _CLASS_NAMES,
)
_CONTINUITY = StreamContinuity(max_stream_gap=1.0)
_NUM_SCENES = 8
_FRAMES_PER_SCENE = 12


def _boxes(xy: np.ndarray) -> torch.Tensor:
    boxes = torch.zeros((len(xy), 9))
    boxes[:, :2] = torch.from_numpy(xy.astype(np.float32))
    boxes[:, 3:6] = 1.0
    return boxes


def _frame(
    frame_id: int,
    gt: Sequence[tuple[float, int]],
    pred: Sequence[tuple[float, int, float]],
    num_points: Sequence[int] | None = None,
) -> Detection3DEvalFrame:
    """A frame of cars on the x axis, ``(x, instance)`` and ``(x, track, score)``."""
    return Detection3DEvalFrame(
        predictions=Detection3DSamplePredictions(
            bboxes_3d=_boxes(np.array([[x, 0.0] for x, _, _ in pred]).reshape(-1, 2)),
            scores_3d=torch.tensor([score for _, _, score in pred], dtype=torch.float32),
            labels_3d=torch.zeros(len(pred), dtype=torch.long),
            instance_ids=torch.tensor([track for _, track, _ in pred], dtype=torch.long),
        ),
        gt_boxes=_boxes(np.array([[x, 0.0] for x, _ in gt]).reshape(-1, 2)),
        gt_labels=torch.zeros(len(gt), dtype=torch.long),
        gt_instance_ids=torch.tensor([instance for _, instance in gt], dtype=torch.long),
        gt_num_points=torch.tensor(num_points or [5] * len(gt), dtype=torch.long),
        frame_meta=frame_meta(None, scene_token="s", timestamp=float(frame_id)),
        key_frame=True,
        frame_id=frame_id,
    )


def _random_scene(scene: int) -> list[Detection3DEvalFrame]:
    """A scene of moving objects with missed, doubled, swapped and far tracks.

    Every fifth frame lies between key frames, and a gap after the seventh ends the stream.
    """
    rng = np.random.default_rng(scene)
    num_objects = 9
    start = rng.uniform(-35, 35, (num_objects, 2))
    velocity = rng.normal(0, 0.5, (num_objects, 2))
    labels = rng.integers(0, 2, num_objects)
    tracks = np.arange(num_objects)
    frames = []
    for step in range(_FRAMES_PER_SCENE):
        present = rng.uniform(size=num_objects) > 0.15
        xy = start + step * velocity
        if step % 4 == 3:
            # Two objects swap their tracks
            tracks[[0, 1]] = tracks[[1, 0]]
        tracked = np.flatnonzero(rng.uniform(size=num_objects) > 0.2)
        # Tracks on nothing, one of them without an identity
        pred_xy = np.concatenate(
            [xy[tracked] + rng.normal(0, 0.8, (len(tracked), 2)), rng.uniform(-45, 45, (3, 2))]
        )
        frames.append(
            Detection3DEvalFrame(
                predictions=Detection3DSamplePredictions(
                    bboxes_3d=_boxes(pred_xy),
                    scores_3d=torch.from_numpy(rng.uniform(size=len(pred_xy)).astype(np.float32)),
                    labels_3d=torch.from_numpy(
                        np.concatenate([labels[tracked], rng.integers(0, 2, 3)])
                    ),
                    instance_ids=torch.from_numpy(
                        np.concatenate([tracks[tracked], [100 + step, 101 + step, -1]])
                    ),
                ),
                gt_boxes=_boxes(xy[present]),
                gt_labels=torch.from_numpy(labels[present]),
                gt_instance_ids=torch.from_numpy(np.flatnonzero(present)),
                gt_num_points=torch.from_numpy(rng.integers(0, 3, int(present.sum()))),
                frame_meta=frame_meta(
                    None,
                    scene_token=f"s{scene}",
                    timestamp=100.0 + 0.5 * step + (3.0 if step > 6 else 0.0),
                ),
                key_frame=step % 5 != 4,
                frame_id=scene * _FRAMES_PER_SCENE + step,
            )
        )
    return frames


def _suite(components: list[Metric] | None = None, **kwargs: object) -> TrackingMetricSuite:
    """Suite of every tracking metric, following the streams of the model."""
    suite = TrackingMetricSuite(
        components=components or [Mota(), Idf1(), Hota()],
        class_names=_CLASS_NAMES,
        score_threshold=0.3,
        min_observed_points=1,
        **kwargs,
    )
    suite.observer.follow_model(_CONTINUITY)
    return suite


def _sweep_suite() -> TrackingMetricSuite:
    return _suite(sweep_score_thresholds=(0.1, 0.3, 0.6), class_table=_CLASS_TABLE)


def _values(report: MetricReport) -> dict[str, float]:
    """Values by name, NaN as ``None`` so reports compare equal."""
    values = {str(key): report.metric_value(key) for key in report.metric_names()}
    return {name: None if math.isnan(value) else value for name, value in values.items()}


def _in_memory() -> dict[str, float]:
    """Metrics of the whole split without files, one lane per scene."""
    suite = _sweep_suite()
    scenes = [_random_scene(scene) for scene in range(_NUM_SCENES)]
    for index in range(_FRAMES_PER_SCENE):
        suite.update(detection_eval_output([scene[index] for scene in scenes]))
    return _values(suite.result(EvalStage.TEST))


def _record(
    suite: TrackingMetricSuite,
    scenes: Sequence[Sequence[Detection3DEvalFrame]],
    directory: Path,
    num_expected_frames: int | None,
    stage: EvalStage = EvalStage.TEST,
    num_eval_workers: int = 0,
) -> dict[str, float]:
    """Metrics through the files of every rank, the scenes of this rank one after the other."""
    suite.bind_stage(stage)
    config = EvaluationConfig()
    recorder = ResultRecorder(
        directory,
        stage,
        [suite],
        evaluation_tables(suite, stage, config),
        RankExchange(config.sync_timeout),
        stream_continuity=_CONTINUITY,
        num_eval_workers=num_eval_workers,
    )
    for frames in scenes:
        for frame in frames:
            eval_output = detection_eval_output([frame])
            recorder.update(eval_output)
            suite.update(eval_output)
    reports = recorder.reports(epoch=0, global_step=0, num_expected_frames=num_expected_frames)
    return _values(reports["track"])


def _record_rank(rank: int, world_size: int, directory: str, expected: dict[str, float]) -> None:
    """Evaluate the scenes of one rank and compare the metrics it is handed."""
    scenes = [_random_scene(scene) for scene in range(rank, _NUM_SCENES, world_size)]
    actual = _record(_sweep_suite(), scenes, Path(directory), _NUM_SCENES * _FRAMES_PER_SCENE)
    unittest.TestCase().assertEqual(actual, expected)


class StoredTrackingTestCase(unittest.TestCase):
    """Shared folder of the result files."""

    def setUp(self) -> None:
        """Create the folder."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def rows(self, table: type[ResultTable], stage: EvalStage = EvalStage.TEST) -> list[dict]:
        """Rows of a table of rank 0."""
        return pq.read_table(self.directory / table.file_name(stage, 0)).to_pylist()


class TestSameMetricsAsInMemory(StoredTrackingTestCase):
    """The files change where the metrics are computed, never their values."""

    def test_one_process_gives_the_in_memory_metrics(self) -> None:
        """
        Input: 8 random scenes with swapped and false tracks, unobserved and far boxes, frames
          between key frames and a gap in time, in one process.
        Expected: every metric equals the in-memory one exactly, and none is trivial.
        """
        expected = _in_memory()
        scenes = [_random_scene(scene) for scene in range(_NUM_SCENES)]
        actual = _record(_sweep_suite(), scenes, self.directory, _NUM_SCENES * _FRAMES_PER_SCENE)

        self.assertEqual(actual, expected)
        self.assertGreater(actual["id_switches"], 0.0)
        self.assertGreater(actual["hota"], 0.0)
        counts = self.rows(TrackingCountsTable)
        # The gap cuts every scene in two
        self.assertEqual(len({row["stream_id"] for row in counts}), 2 * _NUM_SCENES)
        self.assertEqual({row["score_threshold"] for row in counts}, {0.1, 0.3, 0.6})
        frames = {(row["stream_id"], row["scene"]) for row in self.rows(FramesTable)}
        self.assertEqual({(row["stream_id"], row["scene"]) for row in counts}, frames)

    def test_workers_change_no_file(self) -> None:
        """
        Input: the same scenes, one of them cut short, without workers and with two.
        Expected: the same metrics, and the same bytes in every table.
        """
        scenes = [_random_scene(scene) for scene in range(_NUM_SCENES)]
        scenes[0] = scenes[0][:3]
        reports = [
            _record(
                _sweep_suite(),
                scenes,
                self.directory / str(num_workers),
                None,
                num_eval_workers=num_workers,
            )
            for num_workers in (0, 2)
        ]

        self.assertEqual(reports[0], reports[1])
        paths = list((self.directory / "0").glob("*.parquet"))
        self.assertIn(
            TrackingMatchesTable.file_name(EvalStage.TEST, 0), [path.name for path in paths]
        )
        for path in paths:
            other = self.directory / "2" / path.name
            self.assertEqual(path.read_bytes(), other.read_bytes(), path.name)

    @unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
    def test_several_ranks_give_the_in_memory_metrics(self) -> None:
        """
        Input: the same scenes spread over 2 and over 8 ranks.
        Expected: every rank is handed the in-memory metrics exactly.
        """
        expected = _in_memory()
        for world_size in (2, 8):
            with self.subTest(world_size=world_size):
                spawn_gloo_workers(
                    _record_rank,
                    str(self.directory / str(world_size)),
                    expected,
                    world_size=world_size,
                )


class _TrackingModel(MetricEvalMixin, L.LightningModule):
    """A model whose batches are the frames to score, with a memory that survives 1 s."""

    requires_streaming = True

    def __init__(self) -> None:
        super().__init__(metric_suites=[_suite(), _observing_detection_suite()])
        self.logged: dict[str, float] = {}

    @property
    def stream_continuity(self) -> StreamContinuity:
        """The rule of the test scenes."""
        return _CONTINUITY

    def decode_outputs(self, multi_task_batch_inputs, outputs):
        """The frames hold their predictions."""
        return outputs

    def build_eval_output(self, batch, predictions):
        """The frames of the batch."""
        return detection_eval_output(batch)

    def log_dict(self, dictionary, **kwargs) -> None:
        """Keep what would be logged."""
        self.logged |= dictionary


def _observing_detection_suite() -> Detection3DMetricSuite:
    return Detection3DMetricSuite(
        components=[BoxCounts()], class_names=_CLASS_NAMES, ranges=(), min_observed_points=1
    )


class TestModelEvaluation(StoredTrackingTestCase):
    """The lifecycle of a model hands its stream rule to the suites and the files."""

    def test_the_suites_and_the_files_follow_the_rule_of_the_model(self) -> None:
        """
        Input: a car at 0 s, then without points at 1 s and, after a gap the model forgets in, at
          3 s, scored by a tracking and an observing detection suite.
        Expected: both suites count the car twice, the third frame is a stream of its own, and
          tracking and detection share the folder.
        """
        model = _TrackingModel()
        model.trainer = evaluation_trainer(str(self.directory), num_frames=3)
        frames = [
            _frame(0, [(0.0, 1)], [(0.0, 5, 0.9)], [5]),
            _frame(1, [(0.0, 1)], [(0.0, 5, 0.9)], [0]),
            _frame(3, [(0.0, 1)], [(0.0, 6, 0.9)], [0]),
        ]
        model.setup("test")
        model.on_test_epoch_start()
        for index, frame in enumerate(frames):
            model.on_test_batch_end([frame], [frame], index)
        model.on_test_epoch_end()

        self.assertEqual(model.logged["test/track/num_gt"], 2.0)
        self.assertEqual(model.logged["test/track/id_switches"], 0.0)
        self.assertEqual(model.logged["test/det3d/num_gts_car"], 2.0)
        self.directory = next((self.directory / "eval").iterdir())
        rows = self.rows(FramesTable)
        self.assertEqual([row["stream_id"] for row in rows], [0, 0, 1])
        self.assertEqual(len(self.rows(BoxGroundTruthTable)), 3)


class TestTrackingTables(StoredTrackingTestCase):
    """The rows of the two tracking tables."""

    def test_every_box_is_described(self) -> None:
        """
        Input: an object on track 5 and one without points under track 6; then the first object
          missed, with track 7 on nothing; then the object on track 8. The first prediction of the
          first frame is scored too low to count.
        Expected: a matched pair, an ignored track, a miss, a false positive, and a pair that is
          an ID switch and a fragmentation. The ids are the rows of the boxes in their frame.
        """
        frames = [
            _frame(
                0, [(0.0, 1), (20.0, 2)], [(0.0, 4, 0.1), (0.5, 5, 0.9), (20.0, 6, 0.8)], [5, 0]
            ),
            _frame(1, [(0.0, 1)], [(30.0, 7, 0.9)]),
            _frame(2, [(0.0, 1)], [(1.0, 8, 0.9)]),
        ]
        _record(_suite(), [frames], self.directory, 3)
        columns = (
            "frame_id",
            "status",
            "gt_id",
            "pred_id",
            "instance_id",
            "track_id",
            "distance",
            "id_switch",
            "fragmentation",
        )
        rows = self.rows(TrackingMatchesTable)

        self.assertEqual(
            [tuple(row[column] for column in columns) for row in rows],
            [
                (0, "TP", 0, 1, 1, 5, 0.5, False, False),
                (0, "ignored", None, 2, None, 6, None, False, False),
                (1, "FN", 0, None, 1, None, None, False, False),
                (1, "FP", None, 0, None, 7, None, False, False),
                (2, "TP", 0, 0, 1, 8, 1.0, True, True),
            ],
        )
        self.assertEqual({(row["scene"], row["class_name"]) for row in rows}, {("s", "car")})
        self.assertAlmostEqual(rows[0]["score"], 0.9, places=6)
        self.assertIsNone(rows[2]["score"])

    def test_the_matches_are_written_at_the_box_table_stages_alone(self) -> None:
        """
        Input: a suite at validation and at test, box tables at test.
        Expected: the counts at both stages, the matches at test.
        """
        for stage, writes_matches in ((EvalStage.VAL, False), (EvalStage.TEST, True)):
            with self.subTest(stage=stage):
                config = EvaluationConfig(box_table_stages=(EvalStage.TEST,))
                tables = [type(t) for t in evaluation_tables(_suite(), stage, config)]
                self.assertIn(TrackingCountsTable, tables)
                self.assertEqual(TrackingMatchesTable in tables, writes_matches)

    def test_only_the_counts_a_metric_reads_are_written(self) -> None:
        """
        Input: a suite of IDF1 alone with a sweep.
        Expected: one row at the score threshold, with identity counts and without HOTA counts.
        """
        suite = _suite(components=[Idf1()], sweep_score_thresholds=(0.1,))
        report = _record(suite, [[_frame(0, [(0.0, 1)], [(0.5, 5, 0.9)])]], self.directory, 1)
        rows = self.rows(TrackingCountsTable)

        self.assertEqual(report["idf1"], 1.0)
        self.assertEqual([row["score_threshold"] for row in rows], [0.3])
        self.assertEqual(rows[0]["idtp"], 1)
        self.assertEqual(rows[0]["num_frames"], 1)
        self.assertIsNone(rows[0]["hota_tp"])

    def test_a_split_without_boxes_has_no_counts(self) -> None:
        """
        Input: one frame without a box.
        Expected: no row, a count of zero and an undefined MOTA.
        """
        report = _record(_suite(), [[_frame(0, [], [])]], self.directory, 1)

        self.assertEqual(self.rows(TrackingCountsTable), [])
        self.assertEqual(report["num_gt"], 0.0)
        self.assertIsNone(report["mota"])

    def test_a_metric_that_reads_the_frames_is_refused(self) -> None:
        """
        Input: a suite with a metric that reads the frames in memory.
        Expected: AttributeError naming what the files do not hold.
        """

        class _Frames(TrackingMetric):
            def evaluate(self, state, stage) -> MetricReport:
                report = MetricReport()
                report.record("num_frames", float(sum(len(stream) for stream in state.streams)))
                return report

        frames = [_frame(0, [(0.0, 1)], [(0.5, 5, 0.9)])]
        with self.assertRaisesRegex(AttributeError, "streams"):
            _record(_suite(components=[Mota(), _Frames()]), [frames], self.directory, 1)

    def test_frames_on_two_ranks_are_refused(self) -> None:
        """
        Input: two ranks that evaluated the same frame.
        Expected: ValueError, a stream cannot leave one of its frames out.
        """
        for rank in range(2):
            suite = _suite()
            config = EvaluationConfig(box_table_stages=())
            exchange = RankExchange(config.sync_timeout)
            exchange.rank, exchange.world_size = rank, 2
            tables = evaluation_tables(suite, EvalStage.TEST, config)
            recorder = ResultRecorder(
                self.directory, EvalStage.TEST, [suite], tables, exchange, _CONTINUITY
            )
            eval_output = detection_eval_output([_frame(0, [(0.0, 1)], [(0.5, 5, 0.9)])])
            recorder.update(eval_output)
            suite.update(eval_output)
            recorder._write_files(epoch=0, global_step=0)
        reader = ResultReader(self.directory, EvalStage.TEST, 2, None)
        self.addCleanup(reader.close)

        with self.assertRaisesRegex(ValueError, "evaluated by two ranks"):
            suite.finalize(reader)


if __name__ == "__main__":
    unittest.main()
