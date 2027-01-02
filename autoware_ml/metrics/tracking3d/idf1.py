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


"""Identity F1, precision and recall of a temporal 3D detector (ID measures)."""

from __future__ import annotations

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.tracking3d.results import TrackingMetric, TrackingResults
from autoware_ml.metrics.tracking3d.structures import IdentityCounts


class Idf1(TrackingMetric):
    """IDF1, ID precision and ID recall overall, IDF1 per class.

    Every stream pairs its objects with its tracks one to one over all its frames, where CLEAR
    MOT pairs the boxes frame by frame. A track that follows one object from its first frame to
    its last scores 1, and every frame an object spends on another track than its own costs a
    miss and a false positive. A tracked box ``Mota`` counts as neither a match nor a false
    positive is no false positive here either. A metric is NaN where the count it divides by is
    zero.

    Example:
        One object over eight frames, with the track id on it in every frame and ``-`` for a
        miss. MOTA counts an ID switch once, IDF1 counts every frame off the track the object
        keeps::

            frame    1  2  3  4  5  6  7  8
            track    5  6  6  6  6  6  6  6      mota 0.875   idf1 0.875
            track    5  5  5  5  6  6  6  6      mota 0.875   idf1 0.500
            track    5  6  5  6  5  6  5  6      mota 0.125   idf1 0.500
            track    5  5  5  -  -  5  5  5      mota 0.750   idf1 0.857
            track    5  5  5  -  -  6  6  6      mota 0.625   idf1 0.429

        In the last row the object pairs with track 5, three shared frames as with track 6. Its
        3 boxes on track 5 match (IDTP), its 5 other boxes are misses (IDFN) and the 3 boxes of
        track 6 false positives (IDFP), so IDF1 is 2 * 3 / (2 * 3 + 3 + 5) = 0.429.
    """

    needs_identity_counts = True

    def evaluate(self, state: TrackingResults, stage: EvalStage) -> MetricReport:
        """Report the identity metrics from the counts of every class.

        Args:
            state: Tracking results of every stream.
            stage: Evaluation stage being reported.

        Returns:
            The identity report.
        """
        counts = state.identity_counts()
        report = MetricReport()
        for label, label_counts in counts.items():
            if label_counts.num_gt > 0:
                report.record(f"idf1_{state.class_names[label]}", label_counts.idf1)
        totals = IdentityCounts.total(counts.values())
        report.record("idf1", totals.idf1)
        report.record("idp", totals.idp)
        report.record("idr", totals.idr)
        return report
