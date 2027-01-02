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


"""Counts of one stream from its shared CLEAR MOT match."""

from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.tracking3d.hota import Hota
from autoware_ml.metrics.tracking3d.idf1 import Idf1
from autoware_ml.metrics.tracking3d.mota import Mota
from autoware_ml.metrics.tracking3d.results import TrackingState
from autoware_ml.metrics.tracking3d.stream_counts import TrackingStreamMatch
from autoware_ml.metrics.tracking3d.structures import ClearMotCounts
from autoware_ml.metrics.tracking3d.tests.tracking_frame_fixtures import tracking_frame


class TestTrackingStreamMatch(unittest.TestCase):
    """One match of a stream, which every metric counts from."""

    def test_the_matches_are_gathered_by_class_in_time_order(self) -> None:
        """
        Input: a stream of a car on its only track, then on the second of two tracks, with a bus
          in the second frame alone.
        Expected: two matches of the cars in the order of the frames and one of the buses, and no
          entry for another class.
        """
        stream = [
            tracking_frame([0.0], [1], [0.0], [7]),
            tracking_frame([0.0, 50.0], [1, 2], [40.0, 0.0], [8, 7], gt_labels=[0, 1]),
        ]
        classes = TrackingStreamMatch(stream, 2.0, 0.5).classes

        self.assertEqual(list(classes), [0, 1])
        self.assertEqual([frame.match.pairs for frame in classes[0]], [{0: 0}, {0: 1}])
        self.assertEqual([frame.match.pairs for frame in classes[1]], [{}])

    def test_the_events_name_their_frame(self) -> None:
        """
        Input: an object on track 5, missed, then on track 6.
        Expected: first seen in the first frame, an ID switch and a fragmentation in the third.
        """
        stream = [
            tracking_frame([0.0], [1], [0.0], [5]),
            tracking_frame([0.0], [1], [], []),
            tracking_frame([0.0], [1], [0.0], [6]),
        ]
        match = TrackingStreamMatch(stream, 2.0, 0.5)
        events = [frame.events for frame in match.classes[0]]

        self.assertEqual([e.first_seen.tolist() for e in events], [[True], [False], [False]])
        self.assertEqual([e.id_switches.tolist() for e in events], [[False], [False], [True]])
        self.assertEqual([e.fragmentations.tolist() for e in events], [[False], [False], [True]])
        self.assertEqual(
            match.clear_mot_counts(0),
            ClearMotCounts(tp=2, fn=1, id_switches=1, fragmentations=1, num_gt=3, num_gt_tracks=1),
        )

    def test_the_metrics_share_one_match_per_stream_and_threshold(self) -> None:
        """
        Input: two streams scored by MOTA with one sweep threshold, IDF1 and HOTA.
        Expected: every stream is matched twice, once per score threshold.
        """
        stream = [tracking_frame([0.0], [1], [0.0], [5])]
        state = TrackingState(
            streams=[stream, stream],
            class_names=("car",),
            match_distance=2.0,
            score_threshold=0.5,
            sweep_score_thresholds=(0.3, 0.5),
        )
        with patch(
            "autoware_ml.metrics.tracking3d.results.TrackingStreamMatch", wraps=TrackingStreamMatch
        ) as match:
            # The counting functions are read off the patched name
            for name in ("clear_mot_counts", "identity_counts", "hota_curve"):
                setattr(match, name, getattr(TrackingStreamMatch, name))
            for metric in (Mota(), Idf1(), Hota()):
                metric.evaluate(state, EvalStage.TEST)

        self.assertEqual(match.call_count, 4)

    def test_a_total_does_not_depend_on_the_order(self) -> None:
        """
        Input: distance sums whose plain sum depends on the order of the terms.
        Expected: the exactly rounded sum in either order.
        """
        counts = [ClearMotCounts(match_distance_sum=value) for value in (1e16, 1.0, 1.0, 0.1)]
        expected = math.fsum((1e16, 1.0, 1.0, 0.1))

        for ordered in (counts, counts[::-1]):
            self.assertEqual(ClearMotCounts.total(ordered).match_distance_sum, expected)


if __name__ == "__main__":
    unittest.main()
