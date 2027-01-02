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


"""Higher order tracking accuracy of a temporal 3D detector (HOTA)."""

# cspell:ignore Luiten

from __future__ import annotations

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.tracking3d.results import TrackingMetric, TrackingResults
from autoware_ml.metrics.tracking3d.structures import HotaCurve


class Hota(TrackingMetric):
    """HOTA with its detection, association and localization parts overall, HOTA per class.

    The similarity of a ground truth and a tracked box is one minus their BEV center distance
    over the match distance, 1 at no distance and 0 from the match distance on. At a
    localization threshold a pair of boxes matches from that similarity on. The detection
    accuracy is the matches over the boxes of both sides, the association accuracy of a match is
    the matches of its object and its track over the boxes of either, and HOTA is the geometric
    mean of the detection accuracy and the mean association accuracy of the matches. Every
    metric is the mean over the thresholds 0.05 to 0.95 in steps of 0.05, ``loca`` over the
    thresholds with a match alone. The overall values sum the counts of every class and stream
    at a threshold, they are not the mean of the values per class.

    Paper: Luiten, Jonathon, et al. "HOTA: A Higher Order Metric for Evaluating Multi-Object
    Tracking." International Journal of Computer Vision, 2021. https://arxiv.org/abs/2009.07736

    A frame pairs its boxes one to one with the largest total similarity, each weighed by how
    much its object and its track share over the whole stream, so a track keeps its object where
    another box lies nearer. A tracked box that ``Mota`` leaves out is paired as any other box
    and counts as neither a false positive nor a box of its track at the thresholds where it has
    no match. A metric is NaN where the count it divides by is zero.

    How HOTA differs from MOTA and MOTP of ``Mota``:

    - Errors: MOTA subtracts the misses, the false positives and the ID switches from one, over
      the ground truth boxes. Misses and false positives outnumber ID switches, so MOTA follows
      detection and falls below zero with many false positives. HOTA is the geometric mean of a
      detection and an association accuracy, both between 0 and 1, so each weighs as much.
    - Association: MOTA counts an ID switch once, however long the object stays on the wrong
      track, and counts every switch back and forth. HOTA scores every match by the share of
      the boxes of its object and its track that match each other, so it falls with the time
      off the main track and not with the number of switches.
    - Localization: MOTA matches at the match distance alone, a box at 1.9 m counts as one at
      0 m, and MOTP reports the mean distance of those matches apart, in meters and lower is
      better. HOTA matches at every threshold, so a box off its object lowers HOTA itself.
      ``loca`` is its counterpart of MOTP, a similarity where higher is better.
    - Matching: CLEAR MOT keeps the pair of the previous frame and looks at no other frame.
      HOTA pairs every frame by what the objects and the tracks share over the whole stream.

    Example:
        One object over eight frames, with the track id on it in every frame at no distance and
        ``-`` for a miss. A miss costs the detection and the association accuracy, a second track
        costs the association accuracy alone, and HOTA weighs both accuracies alike. MOTA scores
        one ID switch the same early or in the middle, and seven switches far below one::

            frame    1  2  3  4  5  6  7  8
            track    5  5  5  5  5  5  5  5      mota 1.000   deta 1.000   assa 1.000   hota 1.000
            track    5  5  5  5  -  -  -  -      mota 0.500   deta 0.500   assa 0.500   hota 0.500
            track    5  6  6  6  6  6  6  6      mota 0.875   deta 1.000   assa 0.781   hota 0.884
            track    5  5  5  5  6  6  6  6      mota 0.875   deta 1.000   assa 0.500   hota 0.707
            track    5  6  5  6  5  6  5  6      mota 0.125   deta 1.000   assa 0.500   hota 0.707

        In the third row the match of track 5 shares 1 of the 8 boxes of its object and its
        track, every match of track 6 shares 7 of 8, so the association accuracy is
        (1 / 8 + 7 * 7 / 8) / 8 = 0.781 and HOTA is sqrt(1 * 0.781) = 0.884.
    """

    needs_hota_curves = True

    def evaluate(self, state: TrackingResults, stage: EvalStage) -> MetricReport:
        """Report HOTA from the counts of every class.

        Args:
            state: Tracking results of every stream.
            stage: Evaluation stage being reported.

        Returns:
            The HOTA report.
        """
        counts = state.hota_curves()
        report = MetricReport()
        for label, label_counts in counts.items():
            if label_counts.num_gt > 0:
                report.record(f"hota_{state.class_names[label]}", label_counts.hota)
        totals = HotaCurve.total(counts.values())
        report.record("hota", totals.hota)
        report.record("deta", totals.det_a)
        report.record("assa", totals.ass_a)
        report.record("detre", totals.det_re)
        report.record("detpr", totals.det_pr)
        report.record("assre", totals.ass_re)
        report.record("asspr", totals.ass_pr)
        report.record("loca", totals.loc_a)
        return report
