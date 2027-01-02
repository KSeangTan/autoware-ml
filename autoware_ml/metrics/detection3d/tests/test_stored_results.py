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

import numpy as np
import pyarrow.parquet as pq
import torch

from autoware_ml.metrics.base import EvalStage, MetricFilter, MetricRange
from autoware_ml.metrics.detection3d.box_counts import BoxCounts
from autoware_ml.metrics.detection3d.frame_count import FrameCount
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.nds import Nds
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_output import Detection3DEvalFrame
from autoware_ml.metrics.filters import CorridorFilter
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.schemas import ResultTable
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_eval_output,
    detection_frame,
    frame_meta,
    prediction,
)

_CLASS_NAMES = ("car", "truck", "pedestrian")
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


def _random_frames(num_frames: int) -> list[Detection3DEvalFrame]:
    """Frames with near misses, duplicates, ignored boxes, tied scores and empty sides."""
    rng = np.random.default_rng(3)
    frames = []
    for frame_id in range(num_frames):
        num_gt = 0 if frame_id % 7 == 0 else int(rng.integers(1, 12))
        gt = np.zeros((num_gt, 9), dtype=np.float32)
        gt[:, :2] = rng.uniform(-45, 45, (num_gt, 2))
        gt[:, 3:6] = (4.0, 2.0, 1.5)
        labels = rng.integers(0, 3, num_gt)
        # Two predictions around most boxes, and some of their own. None in every fifth frame.
        source = np.repeat(np.arange(num_gt), 2)
        boxes = np.concatenate([gt[source], np.zeros((6, 9), dtype=np.float32)])
        boxes[:, :2] += rng.normal(0, 1.2, (len(boxes), 2))
        boxes[len(source) :, :2] = rng.uniform(-45, 45, (6, 2))
        pred_labels = np.concatenate([labels[source], rng.integers(0, 3, 6)])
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
    ) -> MetricReport:
        """Report of a suite through the files of the ranks."""
        world_size = len(rank_frames)
        directory = self.directory / f"{stage.value}_{world_size}"
        for rank, frames in enumerate(rank_frames):
            clone = suite.clone()
            clone.bind_stage(stage)
            self.assertTrue(clone.stores_results)
            log = FrameLog(is_streaming=False)
            thresholds = {t for c in clone.active_components() for t in c.match_thresholds}
            writer = ResultWriter(
                directory,
                stage,
                rank,
                world_size,
                [ResultTable.FRAMES, ResultTable.DETECTION_MATCHES],
                sorted(thresholds),
            )
            for lane, frame in enumerate(frames):
                log.add(lane, frame)
                clone.update(detection_eval_output([frame]))
            clone.compute_local(writer, log)
            log.write(writer)
            writer.finish(epoch=0, global_step=0)
        return clone.aggregate(ResultReader(directory, stage, world_size, num_expected_frames))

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
        """A suite with a whole scene, a corridor and a map slice."""
        filters = (None, CorridorFilter(width_m=20.0), _EvenFrameFilter())
        return Detection3DMetricSuite(
            components=[
                component
                for metric_filter in filters
                for component in (
                    FrameCount(filter=metric_filter),
                    BoxCounts(filter=metric_filter),
                    MeanAP(filter=metric_filter),
                )
            ],
            ranges=_RANGES,
            min_num_points=2,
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
        padded = [*frames, *frames[:3]]
        self.assert_same(
            self.evaluate(suite, [padded[rank::4] for rank in range(4)], EvalStage.TEST, 13),
            self.in_memory(suite, frames, EvalStage.TEST),
        )

    def test_suite_without_class_names(self) -> None:
        """
        Input: a suite without class names, which reports the labels found in the ground truth.
        Expected: the in-memory metrics.
        """
        frames = _random_frames(20)
        suite = self.suite()
        self.assert_same(
            self.evaluate(suite, [frames[:5], frames[5:]], EvalStage.TEST),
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

    def test_suite_with_a_metric_that_needs_the_boxes_keeps_the_gather(self) -> None:
        """
        Input: a suite with MeanAP at every stage and NDS at test.
        Expected: it goes through the files at validation and gathers its state at test.
        """
        suite = Detection3DMetricSuite(components=[MeanAP(), Nds(stages=["test"])])
        suite.bind_stage(EvalStage.VAL)
        self.assertTrue(suite.stores_results)
        suite.bind_stage(EvalStage.TEST)
        self.assertFalse(suite.stores_results)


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
            self.directory / "val_1" / "detection_matches_val_rank_0.parquet"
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


if __name__ == "__main__":
    unittest.main()
