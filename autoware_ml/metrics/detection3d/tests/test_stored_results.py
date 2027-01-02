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

"""Tests that the metrics of the result files equal the metrics of the boxes in memory."""

from __future__ import annotations

import math
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch

from autoware_ml.metrics.base import EvalStage, Metric, MetricFilter, MetricRange
from autoware_ml.metrics.class_catalog import Detection3DClassTable
from autoware_ml.metrics.detection3d.box_counts import BoxCounts
from autoware_ml.metrics.detection3d.box_matches import BoxMatchTask
from autoware_ml.metrics.detection3d.calibration import CalibrationError
from autoware_ml.metrics.detection3d.collision_weighted_map import CollisionWeightedMeanAP
from autoware_ml.metrics.detection3d.confident_error import ConfidentErrorRate
from autoware_ml.metrics.detection3d.confusion_matrix import ConfusionMatrix
from autoware_ml.metrics.detection3d.corner_error import CornerError
from autoware_ml.metrics.detection3d.critical_fp_fn import CriticalFPFN
from autoware_ml.metrics.detection3d.frame_count import FrameCount
from autoware_ml.metrics.detection3d.heading_ap import HeadingAP
from autoware_ml.metrics.detection3d.heading_flip import HeadingFlipRate
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.nds import Nds
from autoware_ml.metrics.detection3d.nearest_surface_error import NearestSurfaceError
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.detection3d.tp_errors import TpErrors
from autoware_ml.metrics.eval_output import Detection3DEvalFrame
from autoware_ml.metrics.filters import CorridorFilter
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.schemas import FramesTable
from autoware_ml.metrics.results.workers import EvaluationWorkers
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    frame_meta,
    prediction,
)
from autoware_ml.types.metrics import MotionModel


_CLASS_NAMES = ("car", "truck", "pedestrian")
# Every metric of the default suites
_METRICS = (
    FrameCount,
    BoxCounts,
    MeanAP,
    HeadingAP,
    Nds,
    TpErrors,
    CornerError,
    HeadingFlipRate,
    NearestSurfaceError,
    CalibrationError,
    ConfidentErrorRate,
    ConfusionMatrix,
    CriticalFPFN,
    CollisionWeightedMeanAP,
)
_RANGES = (MetricRange("near", 0.0, 30.0), MetricRange("far", 30.0, 60.0))


class _EvenFrameFilter(MetricFilter):
    """Keeps the boxes on the left, and covers the scenes with a map only."""

    name = "left"
    needs_frame_meta = True

    def keep_points(self, points, frame_meta):
        """Points on the left."""
        return points[:, 1] > 0

    def keep_boxes(self, boxes, frame_meta):
        """Boxes on the left."""
        return boxes[:, 1] > 0

    def available(self, frame_meta) -> bool:
        """Whether the scene has a map."""
        return frame_meta.lanelet_map_path is not None


class _MapCollision:
    """A collision provider for the scenes with a map, the boxes beyond 35 m are out of reach."""

    def available(self, lanelet_map_path: str | None) -> bool:
        """Whether the scene has a map."""
        return lanelet_map_path is not None

    def per_box_ttc(self, boxes, labels, ego2global, map_path, scores, score_floor):
        """A tenth of the distance in seconds, NaN below the score floor."""
        distance = np.linalg.norm(boxes[:, :2], axis=1)
        ttc = np.where(distance < 35.0, distance / 10.0, np.inf)
        return ttc if scores is None else np.where(scores >= score_floor, ttc, np.nan)


class _SampleMetric(Metric):
    """A metric that reads the boxes in memory."""

    def evaluate(self, state, stage) -> MetricReport:
        """Count the frames of the state."""
        report = MetricReport()
        report.record("num_samples", float(len(state.samples)))
        return report


def _random_frames(num_frames: int) -> list[Detection3DEvalFrame]:
    """Frames with near misses, duplicates, ignored boxes, tied scores and empty sides."""
    rng = np.random.default_rng(3)
    frames = []
    for frame_id in range(num_frames):
        num_gt = 0 if frame_id % 7 == 0 else int(rng.integers(1, 12))
        gt = np.zeros((num_gt, 9), dtype=np.float32)
        gt[:, :2] = rng.uniform(-45, 45, (num_gt, 2))
        gt[:, 3:6] = rng.uniform(1.0, 5.0, (num_gt, 3))
        gt[:, 6] = rng.uniform(-np.pi, np.pi, num_gt)
        gt[:, 7:9] = rng.normal(0, 3, (num_gt, 2))
        labels = rng.integers(0, 3, num_gt)
        # Two predictions around most boxes, and some of their own. None in every fifth frame.
        source = np.repeat(np.arange(num_gt), 2)
        boxes = np.concatenate([gt[source], np.zeros((6, 9), dtype=np.float32)])
        boxes[:, :2] += rng.normal(0, 1.2, (len(boxes), 2))
        boxes[:, 3:6] += rng.uniform(0.1, 0.5, (len(boxes), 3))
        # Some headings are off by half a turn
        boxes[:, 6] += rng.normal(0, 0.2, len(boxes)) + np.pi * (rng.uniform(size=len(boxes)) > 0.8)
        boxes[:, 7:9] += rng.normal(0, 1, (len(boxes), 2))
        boxes[len(source) :, :2] = rng.uniform(-45, 45, (6, 2))
        pred_labels = np.concatenate([labels[source], rng.integers(0, 3, 6)])
        # Some predictions name another class than the box they lie on
        pred_labels = np.where(
            rng.uniform(size=len(boxes)) > 0.8, rng.integers(0, 3, len(boxes)), pred_labels
        )
        if frame_id % 5 == 0:
            boxes, pred_labels = boxes[:0], pred_labels[:0]
        # One digit only, so the scores tie within and across the frames
        scores = np.round(rng.uniform(0, 1, len(boxes)), 1)
        frames.append(
            detection_frame(
                prediction(
                    torch.from_numpy(boxes), torch.from_numpy(scores), torch.from_numpy(pred_labels)
                ),
                torch.from_numpy(gt),
                torch.from_numpy(labels),
                gt_num_points=torch.from_numpy(rng.integers(0, 6, num_gt)),
                meta=frame_meta(
                    "map.osm" if frame_id % 3 else None, scene_token=f"s{frame_id // 4}"
                ),
                key_frame=frame_id % 11 != 0,
                frame_id=frame_id,
            )
        )
    return frames


class StoredResultsTestCase(unittest.TestCase):
    """Shared fixtures: an evaluation spread over ranks, run one rank after the other."""

    def setUp(self) -> None:
        """Create the folder of the result files."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def evaluate(
        self,
        suite: Detection3DMetricSuite,
        rank_frames: Sequence[Sequence[Detection3DEvalFrame]],
        stage: EvalStage,
        num_expected_frames: int | None = None,
        num_workers: int = 0,
    ) -> MetricReport:
        """Report of a suite through the files of the ranks."""
        world_size = len(rank_frames)
        directory = self.directory / f"{stage.value}_{world_size}_{num_workers}"
        for rank, frames in enumerate(rank_frames):
            clone = suite.clone()
            clone.bind_stage(stage)
            log = FrameLog(stream_continuity=None)
            writer = ResultWriter(
                directory,
                stage,
                rank,
                world_size,
                [FramesTable()] + list(clone.result_tables(writes_boxes=False)),
            )
            for lane, frame in enumerate(frames):
                log.add(lane, frame)
                clone.update(detection_eval_output([frame]))
            with EvaluationWorkers(num_workers) as workers:
                clone.compute_local(writer, log, workers)
            log.write(writer)
            writer.finish(epoch=0, global_step=0)
        return clone.finalize(ResultReader(directory, stage, world_size, num_expected_frames))

    def in_memory(
        self,
        suite: Detection3DMetricSuite,
        frames: Sequence[Detection3DEvalFrame],
        stage: EvalStage,
    ) -> MetricReport:
        """Report of a suite that holds every frame, in the order of the split."""
        clone = suite.clone()
        clone.bind_stage(stage)
        clone.update(detection_eval_output(list(frames)))
        return clone.result(stage)

    def assert_same(self, actual: MetricReport, expected: MetricReport) -> None:
        """Check that two reports hold the same keys in the same order with equal values."""
        self.assertEqual(actual.metric_names(), expected.metric_names())
        for key in expected.metric_names():
            values = actual.metric_value(key), expected.metric_value(key)
            self.assertTrue(
                values[0] == values[1] or all(math.isnan(value) for value in values), (key, values)
            )


class TestSameMetricsAsInMemory(StoredResultsTestCase):
    """The files change where the metrics are computed, never their values."""

    def suite(self, **kwargs: object) -> Detection3DMetricSuite:
        """A suite of every metric with a whole scene, a corridor and a map slice."""
        filters = (None, CorridorFilter(width_m=20.0), _EvenFrameFilter())
        return Detection3DMetricSuite(
            components=[metric(filter=f) for f in filters for metric in _METRICS],
            ranges=_RANGES,
            min_num_points=2,
            collision=_MapCollision(),
            **kwargs,
        )

    def test_every_number_of_ranks_gives_the_in_memory_metrics(self) -> None:
        """
        Input: 60 random frames with tied scores, ignored boxes, frames without predictions or
            ground truth and frames between key frames, spread over 1, 2 and 8 ranks.
        Expected: every key and value of validation and test equals the in-memory one exactly.
        """
        frames = _random_frames(60)
        suite = self.suite(class_names=_CLASS_NAMES)
        for stage in EvalStage:
            expected = self.in_memory(suite, frames, stage)
            for world_size in (1, 2, 8):
                with self.subTest(stage=stage, world_size=world_size):
                    shards = [frames[rank::world_size] for rank in range(world_size)]
                    self.assert_same(self.evaluate(suite, shards, stage, 60), expected)

    def test_frames_repeated_by_a_sampler_change_nothing(self) -> None:
        """
        Input: 13 frames on 4 ranks, filled up to 16 with the first three like a distributed
            sampler does.
        Expected: the metrics of the 13 frames.
        """
        frames = _random_frames(13)
        suite = self.suite(class_names=_CLASS_NAMES)
        padded = frames + frames[:3]
        self.assert_same(
            self.evaluate(suite, [padded[rank::4] for rank in range(4)], EvalStage.TEST, 13),
            self.in_memory(suite, frames, EvalStage.TEST),
        )

    def test_workers_change_no_file(self) -> None:
        """
        Input: 60 random frames matched 7 at a time, without workers and with two.
        Expected: the in-memory metrics, and the same bytes in every table.
        """
        frames = _random_frames(60)
        suite = self.suite(class_names=_CLASS_NAMES)
        expected = self.in_memory(suite, frames, EvalStage.TEST)
        with patch.object(BoxMatchTask, "FRAMES_PER_TASK", 7):
            for num_workers in (0, 2):
                with self.subTest(num_workers=num_workers):
                    report = self.evaluate(suite, [frames], EvalStage.TEST, num_workers=num_workers)
                    self.assert_same(report, expected)
        for path in (self.directory / "test_1_0").glob("*.parquet"):
            other = self.directory / "test_1_2" / path.name
            self.assertEqual(path.read_bytes(), other.read_bytes(), path.name)

    def test_suite_without_class_names(self) -> None:
        """
        Input: a suite without class names, which reports the labels found in the ground truth.
        Expected: the in-memory metrics.
        """
        frames = _random_frames(20)
        suite = Detection3DMetricSuite(
            components=[metric() for metric in _METRICS if metric is not ConfusionMatrix],
            ranges=_RANGES,
            collision=_MapCollision(),
        )
        self.assert_same(
            self.evaluate(suite, [frames[:5], frames[5:]], EvalStage.TEST),
            self.in_memory(suite, frames, EvalStage.TEST),
        )

    def test_grouped_suite(self) -> None:
        """
        Input: a suite that folds cars and trucks into one behaviour group.
        Expected: the in-memory metrics, the matches of both paths are between the groups.
        """
        table = Detection3DClassTable(
            class_names=_CLASS_NAMES,
            group_names=("vehicle", "vru"),
            group_index=np.array([0, 0, 1], dtype=np.int64),
            max_distances=torch.full((3,), 50.0, dtype=torch.float64),
            motion_models=(MotionModel.WHEELED,) * 3,
            max_speeds=(None,) * 3,
        )
        frames = _random_frames(20)
        suite = self.suite(class_names=_CLASS_NAMES, class_table=table, grouped=True)
        self.assert_same(
            self.evaluate(suite, [frames[::2], frames[1::2]], EvalStage.TEST, 20),
            self.in_memory(suite, frames, EvalStage.TEST),
        )

    def test_evaluation_without_boxes(self) -> None:
        """
        Input: two frames without a prediction or a ground truth box, on two ranks.
        Expected: the in-memory metrics, zero counts and a NaN mAP.
        """
        empty = [frame for frame in _random_frames(36) if frame.frame_id in (0, 35)]
        self.assertEqual([len(frame.gt_boxes) for frame in empty], [0, 0])
        empty = [frame.model_copy(update={"key_frame": True}) for frame in empty]
        suite = self.suite(class_names=_CLASS_NAMES)
        self.assert_same(
            self.evaluate(suite, [empty[:1], empty[1:]], EvalStage.TEST),
            self.in_memory(suite, empty, EvalStage.TEST),
        )

    def test_metric_that_needs_the_boxes_is_refused(self) -> None:
        """
        Input: a suite with a metric that reads the boxes in memory.
        Expected: AttributeError naming what the files do not hold.
        """
        suite = Detection3DMetricSuite(components=[_SampleMetric()])
        with self.assertRaisesRegex(AttributeError, "samples"):
            self.evaluate(suite, [_random_frames(4)], EvalStage.TEST)

    def test_criticality_metric_needs_a_collision_provider(self) -> None:
        """
        Input: a suite with CriticalFPFN and no collision provider.
        Expected: an error that names the provider before anything reaches rank 0.
        """
        suite = Detection3DMetricSuite(components=[CriticalFPFN()], class_names=_CLASS_NAMES)
        with self.assertRaisesRegex(ValueError, "collision provider"):
            self.evaluate(suite, [_random_frames(3)], EvalStage.TEST)


class TestMatchRows(StoredResultsTestCase):
    """What a reader finds in ``detection_matches``."""

    def test_rows_hold_every_outcome(self) -> None:
        """
        Input: one frame with a counted box at x=0, a missed box at x=20 and an ignored box at
            x=40, a prediction 0.8 m from the first, a worse one on it, one on the ignored box
            and a lone one.
        Expected: at 1 m one true positive, two false positives, one ignored prediction and one
            false negative. At 0.5 m the worse prediction takes the box instead. Ids refer to the
            rows of the frame.
        """

        def boxes(*xs: float) -> torch.Tensor:
            rows = torch.zeros((len(xs), 7))
            rows[:, 0] = torch.tensor(xs)
            return rows

        frame = detection_frame(
            prediction(
                boxes(40.0, 0.8, 0.0, -10.0),
                torch.tensor([0.9, 0.8, 0.6, 0.4]),
                torch.zeros(4, dtype=torch.long),
            ),
            boxes(40.0, 0.0, 20.0),
            torch.zeros(3, dtype=torch.long),
            gt_num_points=torch.tensor([0, 9, 9]),
            meta=frame_meta(None, scene_token="scene_a"),
            frame_id=17,
        )
        suite = Detection3DMetricSuite(
            components=[MeanAP(thresholds=(0.5, 1.0))],
            class_names=("car",),
            ranges=(),
            min_num_points=1,
        )
        self.evaluate(suite, [[frame]], EvalStage.VAL)
        rows = pq.read_table(
            self.directory / "val_1_0" / "detection_matches_val_rank_0.parquet"
        ).to_pylist()

        columns = ("kind", "pred_id", "gt_id", "status_1m", "matched_id_1m", "status_0p5m")
        self.assertEqual(
            [tuple(row[column] for column in columns) for row in rows],
            [
                ("pred", 0, None, "ignored", None, "ignored"),
                ("pred", 1, None, "TP", 1, "FP"),
                ("pred", 2, None, "FP", None, "TP"),
                ("pred", 3, None, "FP", None, "FP"),
                ("gt", None, 1, "matched", 1, "matched"),
                ("gt", None, 2, "FN", None, "FN"),
            ],
        )
        self.assertAlmostEqual(rows[4]["matched_score_1m"], 0.8, places=6)
        self.assertEqual(
            {(row["frame_id"], row["scene"], row["suite"], row["class_name"]) for row in rows},
            {(17, "scene_a", "det3d", "car")},
        )

    def test_rows_hold_the_errors_and_the_class_agnostic_match(self) -> None:
        """
        Input: a truck at x=10 that a car prediction 0.5 m off covers, and a car at x=20 that a
            car prediction 1 m off with reversed heading covers. Both scenes have a map.
        Expected: within the classes the first prediction is a false positive without errors, and
            class-agnostic it matches the truck. The second carries its errors. Every box carries
            its time-to-collision.
        """
        gt = torch.tensor([[10.0, 0, 0, 4, 2, 1.5, 0], [20.0, 0, 0, 4, 2, 1.5, 0]])
        pred = gt.clone()
        pred[:, 1] = torch.tensor([0.5, 1.0])
        pred[1, 6] = math.pi
        frame = detection_frame(
            prediction(pred, torch.tensor([0.9, 0.8]), torch.zeros(2, dtype=torch.long)),
            gt,
            torch.tensor([1, 0]),
            meta=frame_meta("map.osm"),
            frame_id=0,
        )
        suite = Detection3DMetricSuite(
            components=[TpErrors(thresholds=(2.0,)), CriticalFPFN()],
            class_names=("car", "truck"),
            ranges=(),
            collision=_MapCollision(),
        )
        self.evaluate(suite, [[frame]], EvalStage.TEST)
        folder = self.directory / "test_1_0"
        rows = pq.read_table(folder / "detection_matches_test_rank_0.parquet").to_pylist()

        columns = ("class_name", "kind", "status_2m", "class_agnostic_status_2m")
        columns += ("class_agnostic_matched_label_2m", "ttc")
        expected = [
            ("car", "pred", "FP", "TP", 1, math.hypot(10.0, 0.5) / 10.0),
            ("car", "pred", "TP", "TP", 0, math.hypot(20.0, 1.0) / 10.0),
            ("car", "gt", "matched", "matched", 0, 2.0),
            ("truck", "gt", "FN", "matched", 0, 1.0),
        ]
        for row, values in zip(rows, expected, strict=True):
            self.assertEqual(tuple(row[column] for column in columns[:-1]), values[:-1])
            self.assertAlmostEqual(row["ttc"], values[-1], places=6)
        self.assertAlmostEqual(rows[1]["translation_error_2m"], 1.0)
        self.assertAlmostEqual(rows[1]["orientation_error_2m"], math.pi, places=6)
        self.assertEqual([row["translation_error_2m"] for row in rows[:1] + rows[2:]], [None] * 3)
        frames = pq.read_table(folder / "frames_test_rank_0.parquet").to_pylist()
        self.assertEqual(frames[0]["ttc_suites"], ["det3d"])


if __name__ == "__main__":
    unittest.main()
