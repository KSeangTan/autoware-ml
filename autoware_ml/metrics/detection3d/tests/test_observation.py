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

"""Unit tests for what the stream of a temporal model has observed, as the metrics count it."""

import unittest

import torch

from autoware_ml.dataclasses.batch.frame_meta import FrameMetaSample
from autoware_ml.dataclasses.models.detection3d.predictions import Detection3DSamplePredictions
from autoware_ml.metrics.base import EvalStage, MetricRange
from autoware_ml.metrics.detection3d.box_counts import BoxCounts
from autoware_ml.metrics.detection3d.mean_ap import MeanAP
from autoware_ml.metrics.detection3d.observation import StreamObserver
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_output import Detection3DEvalFrame, Detection3DEvalOutput, EvalOutput
from autoware_ml.metrics.report import MetricKey
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.models.detection3d.task_modules.streaming import StreamContinuity


def _boxes(*xs: float) -> torch.Tensor:
    """Unit boxes on the x axis."""
    boxes = torch.zeros((len(xs), 9), dtype=torch.float32)
    boxes[:, 0] = torch.tensor(xs)
    boxes[:, 3:6] = 1.0
    return boxes


def _frame(
    scene: str,
    gt_xs: tuple[float, ...],
    instance_ids: list[int],
    num_points: list[int],
    pred_xs: tuple[float, ...] = (),
    time: float = 0.0,
    key_frame: bool = True,
) -> Detection3DEvalFrame:
    """One frame of cars of a scene, a key frame by default."""
    return Detection3DEvalFrame(
        predictions=Detection3DSamplePredictions(
            bboxes_3d=_boxes(*pred_xs),
            scores_3d=torch.linspace(0.9, 0.5, len(pred_xs)),
            labels_3d=torch.zeros(len(pred_xs), dtype=torch.long),
        ),
        gt_boxes=_boxes(*gt_xs),
        gt_labels=torch.zeros(len(gt_xs), dtype=torch.long),
        gt_num_points=torch.tensor(num_points, dtype=torch.long),
        gt_instance_ids=torch.tensor(instance_ids, dtype=torch.long),
        key_frame=key_frame,
        frame_meta=FrameMetaSample(
            ego2global=torch.eye(4),
            scene_token=scene,
            timestamp=time,
            key_frame=key_frame,
        ),
    )


class TestStreamObserver(unittest.TestCase):
    def test_an_object_counts_from_its_first_frame_with_enough_points(self) -> None:
        """
        Input: one lane over three frames of a scene, the object seen with 1, 3 and 0 points.
        Expected: unobserved below 2 points, observed from the frame with 3 on, also when its
          points vanish again.
        """
        observer = StreamObserver(min_observed_points=2)

        observed = [
            observer.observe(0, _frame("a", (10.0,), [7], [points], time=time)).tolist()
            for time, points in enumerate((1, 3, 0))
        ]

        self.assertEqual(observed, [[False], [True], [True]])

    def test_a_lane_forgets_its_objects_with_a_new_scene(self) -> None:
        """
        Input: a lane observing object 7, then a frame of another scene with object 7 occluded,
          and a second lane of the first scene.
        Expected: the new scene starts unobserved, every lane follows its own stream.
        """
        observer = StreamObserver(min_observed_points=1)
        observer.observe(0, _frame("a", (10.0,), [7], [5]))

        self.assertEqual(observer.observe(0, _frame("b", (10.0,), [7], [0])).tolist(), [False])
        self.assertEqual(observer.observe(1, _frame("a", (10.0,), [7], [0])).tolist(), [False])

    def test_a_stream_is_one_scene_on_one_lane(self) -> None:
        """
        Input: lane 0 serving two frames of scene a then one of scene b, lane 1 serving scene a.
        Expected: one stream id for the two frames of a on lane 0, new ids for b and for lane 1,
          so a scene the sampler splits between two lanes is two streams.
        """
        observer = StreamObserver(min_observed_points=1)
        stream_ids = []
        for lane, scene, time in ((0, "a", 0.0), (0, "a", 1.0), (1, "a", 2.0), (0, "b", 0.0)):
            observer.observe(lane, _frame(scene, (10.0,), [7], [5], time=time))
            stream_ids.append(observer.stream_id(lane))

        self.assertEqual(stream_ids[0], stream_ids[1])
        self.assertEqual(len(set(stream_ids)), 3)

    def test_a_gap_the_memory_does_not_survive_starts_a_new_stream(self) -> None:
        """
        Input: a model whose memory survives 1 s, a lane with frames of one scene at 0, 1 and 3 s,
          the object with points in the first alone.
        Expected: the frame at 1 s continues the stream, the one at 3 s starts a new one that has
          not observed the object.
        """
        observer = StreamObserver(1, StreamContinuity(max_stream_gap=1.0))
        stream_ids, observed = [], []
        for time, points in ((0.0, 5), (1.0, 0), (3.0, 0)):
            observed += observer.observe(0, _frame("a", (10.0,), [7], [points], time=time)).tolist()
            stream_ids.append(observer.stream_id(0))

        self.assertEqual(observed, [True, True, False])
        self.assertEqual(stream_ids, [0, 0, 1])

    def test_the_frames_between_key_frames_bridge_the_gap(self) -> None:
        """
        Input: a model whose memory survives 1 s, key frames at 0 and 2 s, without and with a
          followed frame at 1 s.
        Expected: two streams without the frame, one with it, as the model passes through it.
        """
        for follows, num_streams in ((False, 2), (True, 1)):
            with self.subTest(follows=follows):
                observer = StreamObserver(1)
                observer.follow_model(StreamContinuity(max_stream_gap=1.0))
                observer.observe(0, _frame("a", (10.0,), [7], [5]))
                first = observer.stream_id(0)
                if follows:
                    observer.follow(0, _frame("a", (), [], [], time=1.0, key_frame=False))
                observer.observe(0, _frame("a", (10.0,), [7], [5], time=2.0))

                self.assertEqual(len({first, observer.stream_id(0)}), num_streams)

    def test_a_followed_frame_shows_no_object(self) -> None:
        """
        Input: a followed frame that holds the object with points, then a frame without points.
        Expected: the object stays unobserved, only the scored frames observe.
        """
        observer = StreamObserver(min_observed_points=1)
        observer.follow(0, _frame("a", (10.0,), [7], [5]))

        observed = observer.observe(0, _frame("a", (10.0,), [7], [0], time=1.0))

        self.assertEqual(observed.tolist(), [False])

    def test_frames_out_of_time_order_are_refused(self) -> None:
        """
        Input: a lane serving a frame of its scene at the time of the previous one, and before it.
        Expected: ValueError naming the lane and the scene, and no error in another scene.
        """
        for time in (5.0, 4.0):
            with self.subTest(time=time):
                observer = StreamObserver(min_observed_points=1)
                observer.observe(0, _frame("a", (), [], [], time=5.0))
                with self.assertRaisesRegex(ValueError, "position 0 .* scene 'a' .* time order"):
                    observer.observe(0, _frame("a", (), [], [], time=time))
                observer.observe(0, _frame("b", (), [], [], time=time))

    def test_the_stream_of_a_lane_without_frames_is_unknown(self) -> None:
        """
        Input: an observer that has seen no frame on lane 0.
        Expected: KeyError for the stream id of lane 0.
        """
        with self.assertRaises(KeyError):
            StreamObserver(min_observed_points=1).stream_id(0)

    def test_a_frame_without_identities_is_refused(self) -> None:
        frame = _frame("a", (10.0,), [7], [5]).model_copy(update={"gt_instance_ids": None})

        with self.assertRaisesRegex(ValueError, "instance ids and the point counts"):
            StreamObserver(min_observed_points=1).observe(0, frame)

    def test_a_negative_threshold_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            StreamObserver(min_observed_points=-1)


class TestObservedDetectionSuite(unittest.TestCase):
    def test_the_detection_of_an_unobserved_box_counts_neither_way(self) -> None:
        """
        Input: a seen car at 10 m and a car at 30 m without points its stream never observed,
          both detected, the second detection scored higher.
        Expected: the unobserved car is ignored with the detection that claims it.
        Check: one GT box and an AP of 1, then a fresh epoch forgets the stream.
        """
        suite = Detection3DMetricSuite(
            components=[BoxCounts(), MeanAP(stages=("val",), thresholds=(2.0,))],
            class_names=("car",),
            min_observed_points=1,
            ranges=(MetricRange("0-100m", 0.0, 100.0),),
        )
        frame = _frame("a", (10.0, 30.0), [1, 2], [5, 0], pred_xs=(30.5, 10.5))
        suite.update(EvalOutput(detection3d=Detection3DEvalOutput(frames=[frame])))

        report = suite.result(EvalStage.VAL)

        self.assertEqual(report.metric_value(MetricKey(name="num_gts_car")), 1.0)
        self.assertAlmostEqual(report.metric_value(MetricKey(name="mAP_car")), 1.0)
        self.assertTrue(suite.requirements().gt_instance_ids)

    def test_the_suite_follows_the_frames_between_key_frames(self) -> None:
        """
        Input: a model whose memory survives 1 s, a car seen at 0 s, a frame between key frames at
          1 s, a padding slot repeating it and the car without points at 2 s.
        Expected: the car stays observed, and the frame log gives the stream the same number.
        """
        continuity = StreamContinuity(max_stream_gap=1.0)
        suite = Detection3DMetricSuite(
            components=[BoxCounts()], class_names=("car",), min_observed_points=1
        )
        suite.observer.follow_model(continuity)
        log = FrameLog(continuity)
        between = _frame("a", (), [], [], time=1.0, key_frame=False)
        frames = (
            _frame("a", (10.0,), [1], [5]),
            between,
            between.model_copy(update={"is_padding": True}),
            _frame("a", (10.0,), [1], [0], time=2.0),
        )
        records = []
        for frame_id, frame in enumerate(frames):
            records.append(log.add(0, frame.model_copy(update={"frame_id": frame_id})))
            suite.update(EvalOutput(detection3d=Detection3DEvalOutput(frames=[frame])))

        report = suite.result(EvalStage.VAL)

        self.assertEqual(report.metric_value(MetricKey(name="num_gts_car")), 2.0)
        self.assertIsNone(records[2])
        self.assertEqual(
            {record.stream_id for record in records if record}, {suite.observer.stream_id(0)}
        )

    def test_a_fresh_epoch_forgets_what_the_streams_observed(self) -> None:
        """
        Input: a car observed with points, a reset, then the car without points in its scene.
        Expected: after the reset the car is unobserved again, so it counts as no GT box.
        """
        suite = Detection3DMetricSuite(
            components=[BoxCounts()], class_names=("car",), min_observed_points=1
        )
        suite.update(
            EvalOutput(detection3d=Detection3DEvalOutput(frames=[_frame("a", (10.0,), [1], [5])]))
        )
        suite.reset()
        suite.update(
            EvalOutput(detection3d=Detection3DEvalOutput(frames=[_frame("a", (10.0,), [1], [0])]))
        )

        report = suite.result(EvalStage.VAL)

        self.assertEqual(report.metric_value(MetricKey(name="num_gts_car")), 0.0)


if __name__ == "__main__":
    unittest.main()
