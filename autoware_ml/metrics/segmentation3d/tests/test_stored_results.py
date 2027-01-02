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

"""Tests that the segmentation metrics of the result files equal those of the sums in memory."""

from __future__ import annotations

import math
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path

import lightning as L
import numpy as np
import pyarrow.parquet as pq
import torch

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.metrics.base import EvalStage, Metric, MetricFilter, MetricRange, MetricSuite
from autoware_ml.metrics.class_catalog import Segmentation3DClassTable
from autoware_ml.metrics.detection3d.box_counts import BoxCounts
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_mixin import MetricEvalMixin
from autoware_ml.metrics.eval_output import (
    Detection3DEvalOutput,
    EvalOutput,
    Segmentation3DEvalFrame,
    Segmentation3DEvalOutput,
)
from autoware_ml.metrics.report import MetricKey, MetricReport
from autoware_ml.metrics.results.config import EvaluationConfig
from autoware_ml.metrics.results.rank_exchange import RankExchange
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.recorder import ResultRecorder
from autoware_ml.metrics.segmentation3d.accuracy import Accuracy
from autoware_ml.metrics.segmentation3d.calibration import CalibrationError
from autoware_ml.metrics.segmentation3d.confident_error import ConfidentErrorRate
from autoware_ml.metrics.segmentation3d.confusion_matrix import ConfusionMatrix
from autoware_ml.metrics.segmentation3d.entropy_auroc import UncertaintyUsefulness
from autoware_ml.metrics.segmentation3d.error_clusters import ErrorClusters
from autoware_ml.metrics.segmentation3d.frame_count import FrameCount
from autoware_ml.metrics.segmentation3d.iou import IoU
from autoware_ml.metrics.segmentation3d.partial_detection3d import PartialDetection3DScore
from autoware_ml.metrics.segmentation3d.point_cloud import Segmentation3DPointCloudMetricSuite
from autoware_ml.metrics.segmentation3d.precision_recall_f1 import PrecisionRecallF1
from autoware_ml.metrics.segmentation3d.schemas import (
    SegmentationCountsTable,
    SegmentationPointsTable,
    SegmentationStatsTable,
)
from autoware_ml.metrics.segmentation3d.suite import Segmentation3DConfusionMatrixMetricSuite
from autoware_ml.metrics.segmentation3d.tolerant_error import NeighbourhoodTolerantErrorRate
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_frame,
    empty_prediction,
    evaluation_trainer,
    frame_meta,
    segmentation_eval_output,
    segmentation_frame,
)
from autoware_ml.utils.tests.distributed_fixtures import GLOO_AVAILABLE, spawn_gloo_workers

_CLASS_NAMES = ("car", "pedestrian", "road", "sidewalk")
_CLASS_TABLE = Segmentation3DClassTable.from_catalog(
    {
        "car": {"group": "object"},
        "pedestrian": {"group": "object"},
        "road": {"group": "flat"},
        "sidewalk": {"group": "flat"},
    },
    _CLASS_NAMES,
)
_RANGES = (MetricRange("0-20m", 0.0, 20.0), MetricRange("20-40m", 20.0, 40.0, stages=("test",)))
_NUM_FRAMES = 13


class _AheadFilter(MetricFilter):
    """Keeps what lies ahead of ego, in the scenes that have a map."""

    name = "ahead"
    needs_frame_meta = True

    def keep_points(self, points: np.ndarray, frame_meta: FrameMetaSample | None) -> np.ndarray:
        return points[:, 0] > 0.0

    def keep_boxes(self, boxes: np.ndarray, frame_meta: FrameMetaSample | None) -> np.ndarray:
        return boxes[:, 0] > 0.0

    def available(self, frame_meta: FrameMetaSample | None) -> bool:
        return frame_meta is not None and frame_meta.lanelet_map_path is not None


class _BehindFilter(_AheadFilter):
    """Another filter under the name of the first."""

    @property
    def cache_key(self) -> str:
        return "behind"


def _frame(frame_id: int, num_points: int = 400) -> Segmentation3DEvalFrame:
    """Random points, three frames a scene. Every other scene has no map, frame 4 no point."""
    generator = torch.Generator().manual_seed(frame_id)
    num_points = 0 if frame_id == 4 else num_points
    boxes = torch.zeros((6, 7))
    boxes[:, :2] = torch.rand((6, 2), generator=generator) * 60.0 - 30.0
    boxes[:, 3:6] = 4.0
    coord = torch.rand((num_points, 3), generator=generator) * 60.0 - 30.0
    coord[:, 2] = 0.0
    scores = torch.softmax(torch.randn((num_points, 4), generator=generator) * 2.0, dim=1)
    scene = frame_id // 3
    return segmentation_frame(
        pred=scores.argmax(dim=1),
        # The ignore index is -1
        target=torch.randint(-1, 4, (num_points,), generator=generator),
        coord=coord,
        scores=scores,
        meta=frame_meta(
            None if scene % 2 else "map.osm", scene_token=f"scene_{scene}", timestamp=frame_id
        ),
        gt_boxes=boxes,
        gt_box_labels=torch.randint(0, 2, (6,), generator=generator),
        frame_id=frame_id,
    )


def _confusion_suite(grouped: bool = False) -> Segmentation3DConfusionMatrixMetricSuite:
    return Segmentation3DConfusionMatrixMetricSuite(
        components=[
            metric(filter=metric_filter)
            for metric_filter in (None, _AheadFilter())
            for metric in (IoU, Accuracy, PrecisionRecallF1, ConfusionMatrix, FrameCount)
        ],
        num_classes=4,
        class_names=_CLASS_NAMES,
        ranges=_RANGES,
        class_table=_CLASS_TABLE,
        grouped=grouped,
        prefix="seg3d_grouped" if grouped else "seg3d",
    )


def _point_metrics(metric_filter: MetricFilter | None) -> list[Metric]:
    return [
        CalibrationError(filter=metric_filter),
        ConfidentErrorRate(filter=metric_filter),
        UncertaintyUsefulness(filter=metric_filter),
        ErrorClusters(cluster_radius=2.0, filter=metric_filter),
        NeighbourhoodTolerantErrorRate(radius=2.0, filter=metric_filter),
        FrameCount(filter=metric_filter),
    ]


def _point_suite() -> Segmentation3DPointCloudMetricSuite:
    boxes = PartialDetection3DScore(
        det3d_class_names=_CLASS_NAMES[:2],
        seg3d_class_names=_CLASS_NAMES,
        class_names=_CLASS_NAMES[:2],
    )
    return Segmentation3DPointCloudMetricSuite(
        components=[*_point_metrics(None), *_point_metrics(_AheadFilter()), boxes],
        grouped_components=[*_point_metrics(None), *_point_metrics(_AheadFilter())],
        num_classes=4,
        class_names=_CLASS_NAMES,
        ranges=_RANGES,
        class_table=_CLASS_TABLE,
    )


def _suites() -> list[MetricSuite]:
    return [_confusion_suite(), _confusion_suite(grouped=True), _point_suite()]


def _in_memory(
    frames: Sequence[Segmentation3DEvalFrame], stage: EvalStage
) -> dict[str, MetricReport]:
    """The reports of one process that writes no files."""
    reports = {}
    for suite in _suites():
        suite.bind_stage(stage)
        suite.update(segmentation_eval_output(frames))
        reports[suite.prefix] = suite.result(stage)
    return reports


def _record(
    directory: Path,
    suites: Sequence[MetricSuite],
    batches: Sequence[EvalOutput],
    num_expected_frames: int,
    stage: EvalStage = EvalStage.TEST,
    scenes: tuple[str, ...] = (),
    num_eval_workers: int = 0,
) -> Mapping[str, MetricReport]:
    """Evaluate the batches of this rank through the result files."""
    config = EvaluationConfig(point_table_scenes=scenes)
    model = MetricEvalMixin(metric_suites=suites)
    model.evaluation_config = config
    suites = list(model._stage_suites(stage))
    recorder = ResultRecorder(
        directory,
        stage,
        suites,
        model._result_tables(stage),
        RankExchange(config.sync_timeout),
        stream_continuity=None,
        point_table_scenes=scenes,
        num_eval_workers=num_eval_workers,
    )
    for batch in batches:
        recorder.update(batch)
        for suite in suites:
            suite.update(batch)
    return recorder.reports(epoch=0, global_step=0, num_expected_frames=num_expected_frames)


def _assert_equal_reports(
    case: unittest.TestCase,
    reports: Mapping[str, MetricReport],
    expected: Mapping[str, MetricReport],
    tolerance: float,
) -> None:
    """The same keys with the same values, the counts exactly and the rest to ``tolerance``."""
    case.assertEqual(reports.keys(), expected.keys())
    for prefix, report in expected.items():
        case.assertGreater(len(report), 0)
        case.assertEqual(reports[prefix].metric_names(), report.metric_names())
        allowed = tolerance if prefix == "seg3d_pt" else 0.0
        for key in report.metric_names():
            value, found = report.metric_value(key), reports[prefix].metric_value(key)
            case.assertTrue(
                (math.isnan(value) and math.isnan(found)) or abs(value - found) <= allowed,
                f"{prefix} {key}: {found} instead of {value}",
            )


def _rank_frames(rank: int, world_size: int) -> list[int]:
    """Frames a plain distributed sampler gives a rank, some of them twice to fill the ranks."""
    num_samples = math.ceil(_NUM_FRAMES / world_size)
    return [index % _NUM_FRAMES for index in range(rank, num_samples * world_size, world_size)]


def _check_rank(
    rank: int, world_size: int, directory: str, expected: Mapping[str, MetricReport]
) -> None:
    """Evaluate the frames of one rank and compare the reports with those of one process."""
    frame_ids = _rank_frames(rank, world_size)
    batches = [
        segmentation_eval_output([_frame(index) for index in frame_ids[start : start + 2]])
        for start in range(0, len(frame_ids), 2)
    ]
    reports = _record(Path(directory), _suites(), batches, _NUM_FRAMES)
    _assert_equal_reports(unittest.TestCase(), reports, expected, tolerance=1e-12)


class _ResultFilesTestCase(unittest.TestCase):
    """Base of the tests that write into a folder of their own."""

    def setUp(self) -> None:
        """Create the folder."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)


class TestReportsOfResultFiles(_ResultFilesTestCase):
    """The files of one process give the reports of the sums in memory."""

    def test_every_metric_slice_and_window(self) -> None:
        """
        Input: 13 frames in batches of 4, one without a point and half of the scenes without a map,
            at both stages.
        Expected: every key of every suite has exactly the value computed without files.
        """
        frames = [_frame(index) for index in range(_NUM_FRAMES)]
        batches = [
            segmentation_eval_output(frames[start : start + 4])
            for start in range(0, _NUM_FRAMES, 4)
        ]
        for stage in (EvalStage.VAL, EvalStage.TEST):
            with self.subTest(stage=stage):
                reports = _record(self.directory, _suites(), batches, _NUM_FRAMES, stage)
                _assert_equal_reports(self, reports, _in_memory(frames, stage), tolerance=0.0)

    def test_workers_change_no_file(self) -> None:
        """
        Input: the same 13 frames in batches of 4, without workers and with two.
        Expected: the in-memory values exactly, and the same bytes in every table.
        """
        frames = [_frame(index) for index in range(_NUM_FRAMES)]
        batches = [
            segmentation_eval_output(frames[start : start + 4])
            for start in range(0, _NUM_FRAMES, 4)
        ]
        expected = _in_memory(frames, EvalStage.TEST)
        for num_workers in (0, 2):
            folder = self.directory / str(num_workers)
            reports = _record(folder, _suites(), batches, _NUM_FRAMES, num_eval_workers=num_workers)
            _assert_equal_reports(self, reports, expected, tolerance=0.0)
        for path in (self.directory / "0").glob("*.parquet"):
            other = self.directory / "2" / path.name
            self.assertEqual(path.read_bytes(), other.read_bytes(), path.name)

    def test_slice_and_split_without_a_frame(self) -> None:
        """
        Input: a split of one frame without a map, and one of a frame between key frames.
        Expected: the values computed without files, for the slices without a frame as well.
        """
        unscored = _frame(3).model_copy(update={"key_frame": False})
        for name, frame in (("without_map", _frame(3)), ("unscored", unscored)):
            with self.subTest(split=name):
                batches = [segmentation_eval_output([frame])]
                reports = _record(self.directory / name, _suites(), batches, 1)
                expected = _in_memory([frame], EvalStage.TEST)
                _assert_equal_reports(self, reports, expected, tolerance=0.0)

    def test_scores_of_one_scene(self) -> None:
        """
        Input: the counts of a split of 13 frames.
        Expected: the rows of one scene add up to the confusion matrix of its frames alone.
        """
        frames = [_frame(index) for index in range(_NUM_FRAMES)]
        _record(self.directory, _suites(), [segmentation_eval_output(frames)], _NUM_FRAMES)
        path = self.directory / SegmentationCountsTable.file_name(EvalStage.TEST, 0)
        confusion = np.zeros((4, 4))
        for row in pq.read_table(path).to_pylist():
            if (row["suite"], row["slice"], row["window"], row["scene"]) == (
                "seg3d",
                "",
                "",
                "scene_2",
            ):
                confusion[row["gt_label"], row["pred_label"]] += row["num_points"]
                self.assertEqual(row["gt_class"], _CLASS_NAMES[row["gt_label"]])
        suite = _confusion_suite()
        suite.update(segmentation_eval_output(frames[6:9]))
        np.testing.assert_array_equal(confusion, suite.confusion[0, 0].numpy())
        self.assertGreater(confusion.sum(), 0)

    def test_points_are_not_kept(self) -> None:
        """
        Input: the sums of a split with 400 and with 4000 points per frame.
        Expected: the table of the sums has as many rows, and as many values, for both.
        """
        sizes = []
        for num_points in (400, 4000):
            folder = self.directory / str(num_points)
            frames = [_frame(index, num_points) for index in range(3)]
            _record(folder, [_point_suite()], [segmentation_eval_output(frames)], 3)
            table = pq.read_table(folder / SegmentationStatsTable.file_name(EvalStage.TEST, 0))
            sizes.append((table.num_rows, sum(len(row) for row in table["values"].to_pylist())))
        self.assertEqual(sizes[0], sizes[1])


@unittest.skipUnless(GLOO_AVAILABLE, "gloo backend unavailable")
class TestReportsOfSeveralRanks(_ResultFilesTestCase):
    """The reports do not depend on the number of ranks."""

    def test_ranks_with_repeated_frames(self) -> None:
        """
        Input: 13 frames on 2 and on 8 ranks, where the sampler repeats 1 and 3 frames.
        Expected: every rank gets the values of one process, so no frame counts twice.
        """
        expected = _in_memory([_frame(index) for index in range(_NUM_FRAMES)], EvalStage.TEST)
        for world_size in (2, 8):
            with self.subTest(world_size=world_size):
                folder = self.directory / str(world_size)
                spawn_gloo_workers(_check_rank, str(folder), expected, world_size=world_size)


class TestRepeatedFrames(_ResultFilesTestCase):
    """A repeated frame the sums of a rank do not tell apart is refused."""

    def _write_rank(self, rank: int, frame_ids: Sequence[int]) -> None:
        suite = _point_suite()
        exchange = RankExchange(EvaluationConfig().sync_timeout)
        exchange.rank, exchange.world_size = rank, 2
        model = MetricEvalMixin(metric_suites=[suite])
        recorder = ResultRecorder(
            self.directory,
            EvalStage.TEST,
            [suite],
            model._result_tables(EvalStage.TEST),
            exchange,
            stream_continuity=None,
        )
        batch = segmentation_eval_output([_frame(index) for index in frame_ids])
        recorder.update(batch)
        suite.update(batch)
        recorder._write_files(epoch=0, global_step=0)

    def test_repeated_frame_before_the_last_one(self) -> None:
        """
        Input: rank 1 evaluates frame 0 of rank 0 as its last frame, then as its first.
        Expected: the first gives the values of the three frames, the second raises.
        """
        self._write_rank(0, [0, 1])
        self._write_rank(1, [2, 0])
        suite = _point_suite()
        report = suite.finalize(ResultReader(self.directory, EvalStage.TEST, 2, 3))
        expected = _in_memory([_frame(index) for index in range(3)], EvalStage.TEST)
        _assert_equal_reports(
            self, {"seg3d_pt": report}, {"seg3d_pt": expected["seg3d_pt"]}, tolerance=1e-12
        )

        self._write_rank(1, [0, 2])
        reader = ResultReader(self.directory, EvalStage.TEST, 2, 3)
        with self.assertRaisesRegex(ValueError, "before its last frame"):
            suite.finalize(reader)


class TestPointsTable(_ResultFilesTestCase):
    """The points of chosen scenes are written for analysis."""

    def test_only_the_points_of_the_chosen_scene(self) -> None:
        """
        Input: 13 frames in five scenes, the points of scene_2 asked for.
        Expected: the table holds every point of its three frames, ignored ones without a class
            name, and the probability of the predicted class.
        """
        frames = [_frame(index) for index in range(_NUM_FRAMES)]
        batches = [segmentation_eval_output(frames)]
        _record(self.directory, _suites(), batches, _NUM_FRAMES, scenes=("scene_2",))
        rows = pq.read_table(
            self.directory / SegmentationPointsTable.file_name(EvalStage.TEST, 0)
        ).to_pylist()
        self.assertEqual(len(rows), sum(len(frame.pred) for frame in frames[6:9]))
        self.assertEqual({row["scene"] for row in rows}, {"scene_2"})
        self.assertIn(-1, {row["gt_label"] for row in rows})
        for row in rows:
            frame, point = frames[row["frame_id"]], row["point_id"]
            self.assertEqual([row["x"], row["y"], row["z"]], frame.coord[point].tolist())
            self.assertEqual(row["pred_label"], int(frame.pred[point]))
            self.assertEqual(row["confidence"], float(frame.scores[point].max()))
            label = int(frame.target[point])
            self.assertEqual(row["gt_class"], None if label < 0 else _CLASS_NAMES[label])

    def test_no_points_unless_asked_for(self) -> None:
        """
        Input: a model with segmentation suites and the default settings.
        Expected: no table of points.
        """
        tables = MetricEvalMixin(metric_suites=_suites())._result_tables(EvalStage.TEST)
        self.assertNotIn(SegmentationPointsTable, [type(table) for table in tables])


class TestJointModel(_ResultFilesTestCase):
    """A model that detects boxes and segments points writes one folder."""

    def _batch(self, detection_ids: Sequence[int], points_ids: Sequence[int]) -> EvalOutput:
        points = [_frame(index) for index in points_ids]
        return EvalOutput(
            detection3d=Detection3DEvalOutput(
                frames=[
                    detection_frame(
                        empty_prediction(),
                        torch.zeros((1, 9)),
                        torch.zeros(1),
                        meta=_frame(index).frame_meta,
                        frame_id=index,
                    )
                    for index in detection_ids
                ]
            ),
            segmentation3d=Segmentation3DEvalOutput(frames=points),
        )

    def _suites(self) -> list[MetricSuite]:
        return [
            Detection3DMetricSuite(
                components=[BoxCounts()], class_names=("car", "pedestrian"), ranges=()
            ),
            _confusion_suite(),
        ]

    def test_both_tasks_share_the_frames(self) -> None:
        """
        Input: three frames with one box each and their points.
        Expected: both suites report, and the frames table counts boxes and points.
        """
        batches = [self._batch([0, 1, 2], [0, 1, 2])]
        reports = _record(self.directory, self._suites(), batches, 3)
        self.assertEqual(reports["det3d"].metric_value(MetricKey(name="num_gts_car")), 3.0)
        self.assertEqual(reports["seg3d"].metric_value(MetricKey(name="num_frames")), 3.0)
        frames = pq.read_table(self.directory / "frames_test_rank_0.parquet")
        self.assertEqual(frames["num_gt"].to_pylist(), [1, 1, 1])
        self.assertEqual(frames["num_points"].to_pylist(), [400, 400, 400])

    def test_tasks_on_different_frames_are_refused(self) -> None:
        """
        Input: batches whose tasks hold other frames, or not as many.
        Expected: ValueError, the tables could not name the frames.
        """
        for name, points_ids in (("other", [0, 2]), ("fewer", [0])):
            with self.subTest(frames=name), self.assertRaisesRegex(ValueError, "the same frames"):
                batches = [self._batch([0, 1], points_ids)]
                _record(self.directory / name, self._suites(), batches, 2)


class TestSuiteChecks(unittest.TestCase):
    """Configurations the result files cannot hold are refused when the suite is built."""

    def test_two_filters_of_one_name_are_refused(self) -> None:
        """
        Input: a suite with two different filters of one name.
        Expected: ValueError naming the filter.
        """
        components = [IoU(filter=_AheadFilter()), IoU(filter=_BehindFilter())]
        with self.assertRaisesRegex(ValueError, "different filters named .*ahead"):
            Segmentation3DConfusionMatrixMetricSuite(components=components, num_classes=4)

    def test_report_of_a_stage_that_was_not_counted(self) -> None:
        """
        Input: a point suite that counted a frame for the validation, asked for the test.
        Expected: ValueError, the windows of the test were not counted.
        """
        suite = _point_suite()
        suite.bind_stage(EvalStage.VAL)
        suite.update(segmentation_eval_output([_frame(0)]))
        with self.assertRaisesRegex(ValueError, "Bind the stage"):
            suite.result(EvalStage.TEST)


class _SegmentationModel(MetricEvalMixin, L.LightningModule):
    """A model that only segments and hands over the evaluated frames as they are."""

    requires_streaming = False

    def decode_outputs(self, multi_task_batch_inputs, outputs):
        """Nothing to decode."""
        return None

    def build_eval_output(self, batch: EvalOutput, predictions) -> EvalOutput:
        """The batch is the eval output."""
        return batch

    def log_dict(self, dictionary: Mapping[str, float], **kwargs) -> None:
        """Keep the logged values."""
        self.logged = dict(dictionary)


class TestModel(_ResultFilesTestCase):
    """The metric lifecycle of a model that predicts no boxes."""

    def test_epoch_of_a_segmentation_model(self) -> None:
        """
        Input: a test epoch of one batch on a model with every segmentation suite.
        Expected: the values of the suites without files, logged under their prefixes.
        """
        frames = [_frame(index) for index in range(3)]
        model = _SegmentationModel(metric_suites=_suites())
        model.trainer = evaluation_trainer(str(self.directory), 3)
        model.setup("test")
        model.on_test_epoch_start()
        model.on_test_batch_end({}, segmentation_eval_output(frames), 0)
        model.on_test_epoch_end()
        expected = MetricReport()
        for prefix, report in _in_memory(frames, EvalStage.TEST).items():
            expected.merge(report, prefix=prefix)
        logged = expected.to_log_dict("test")
        self.assertEqual(model.logged.keys(), logged.keys())
        np.testing.assert_array_equal(list(model.logged.values()), list(logged.values()))


if __name__ == "__main__":
    unittest.main()
