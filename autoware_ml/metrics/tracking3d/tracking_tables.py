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


"""Rows of ``tracking_counts`` and ``tracking_matches``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pyarrow as pa
from jaxtyping import Bool, Float, Int64, Shaped

from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.schemas import MatchStatus
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.metrics.tracking3d.schemas import TrackingCountsTable, TrackingMatchesTable
from autoware_ml.metrics.tracking3d.stream_counts import ClassFrameMatch, TrackingStreamMatch
from autoware_ml.metrics.tracking3d.structures import HotaCounts, IdentityCounts, TrackingFrame


class _MatchRows(NamedTuple):
    """Rows of one class in one frame: its ground truth boxes, then the tracked boxes without one.

    The ids, the score and the distance are zero on a side that has no box.
    """

    frame_id: Int64[np.ndarray, " num_rows"]
    label: Int64[np.ndarray, " num_rows"]
    status: Shaped[np.ndarray, " num_rows"]
    has_gt: Bool[np.ndarray, " num_rows"]
    has_pred: Bool[np.ndarray, " num_rows"]
    gt_id: Int64[np.ndarray, " num_rows"]
    pred_id: Int64[np.ndarray, " num_rows"]
    instance_id: Int64[np.ndarray, " num_rows"]
    track_id: Int64[np.ndarray, " num_rows"]
    score: Float[np.ndarray, " num_rows"]
    distance: Float[np.ndarray, " num_rows"]
    id_switch: Bool[np.ndarray, " num_rows"]
    fragmentation: Bool[np.ndarray, " num_rows"]

    @classmethod
    def from_match(cls, label: int, frame: ClassFrameMatch) -> _MatchRows:
        """Describe every box of a class in a frame.

        Args:
            label: The class.
            frame: Match of the class in the frame, whose boxes name their rows.

        Returns:
            The rows.

        Raises:
            ValueError: If the frame carries no ids for the result files.
        """
        match, events = frame.match, frame.events
        matcher = match.matcher
        if matcher.frame_id is None or matcher.gt_rows is None or matcher.pred_rows is None:
            raise ValueError("The tracking matches need the ids of the frames and of their boxes.")
        num_gt, num_unpaired = len(matcher.gt_ids), len(match.unpaired)
        # Index of the box on either side, -1 without one
        gt = np.concatenate([np.arange(num_gt), np.full(num_unpaired, -1)])
        pred = np.concatenate([np.full(num_gt, -1), match.unpaired])
        pred[list(match.pairs)] = list(match.pairs.values())
        has_gt, has_pred = gt >= 0, pred >= 0
        is_pair = has_gt & has_pred
        status = np.where(
            is_pair, MatchStatus.TRUE_POSITIVE.value, MatchStatus.FALSE_NEGATIVE.value
        )
        status = np.where(has_gt, status, MatchStatus.FALSE_POSITIVE.value).astype(object)
        status[~has_gt & np.isin(pred, match.left_out)] = MatchStatus.IGNORED.value
        distance = np.zeros(len(gt))
        distance[is_pair] = matcher.distance[gt[is_pair], pred[is_pair]]
        no_event = np.zeros(num_unpaired, dtype=bool)
        return cls(
            frame_id=np.full(len(gt), matcher.frame_id, dtype=np.int64),
            label=np.full(len(gt), label, dtype=np.int64),
            status=status,
            has_gt=has_gt,
            has_pred=has_pred,
            gt_id=cls._take(matcher.gt_rows, gt),
            pred_id=cls._take(matcher.pred_rows, pred),
            instance_id=cls._take(matcher.gt_ids, gt),
            track_id=cls._take(matcher.pred_ids, pred),
            score=cls._take(matcher.pred_scores, pred),
            distance=distance,
            id_switch=np.concatenate([events.id_switches, no_event]),
            fragmentation=np.concatenate([events.fragmentations, no_event]),
        )

    @staticmethod
    def _take(
        values: Shaped[np.ndarray, " num_boxes"], indices: Int64[np.ndarray, " num_rows"]
    ) -> Shaped[np.ndarray, " num_rows"]:
        """Value of every indexed box, zero where the index is -1."""
        taken = np.zeros(len(indices), dtype=values.dtype)
        taken[indices >= 0] = values[indices[indices >= 0]]
        return taken


class TrackingTableWriter:
    """Writes what one tracking suite found in the streams of this rank."""

    def __init__(
        self, writer: ResultWriter, frames: FrameLog, suite: str, class_names: tuple[str, ...]
    ) -> None:
        """Keep what the streams of the suite share.

        Args:
            writer: Writer of the result files of this rank.
            frames: Frames this rank evaluated.
            suite: Log prefix of the suite.
            class_names: Class names in label order.
        """
        self._writer = writer
        self._frames = frames
        self._suite = suite
        self._class_names = class_names

    def append_counts(
        self,
        stream_id: int,
        stream: Sequence[TrackingFrame],
        match: TrackingStreamMatch,
        score_threshold: float,
        with_identity: bool = False,
        with_hota: bool = False,
    ) -> None:
        """Write one row of ``tracking_counts`` for every class of a stream.

        Args:
            stream_id: Identity of the stream.
            stream: Scored frames of the stream.
            match: Match of the stream.
            score_threshold: Score from which a tracked box counts in ``match``.
            with_identity: Whether to count the identity matches.
            with_hota: Whether to count the HOTA matches.
        """
        if not match.classes:
            return
        scene = self._frames.columns_of([stream[0].frame_id])["scene"][0].as_py()
        rows = []
        for label in match.classes:
            identity = match.identity_counts(label).model_dump() if with_identity else {}
            curve = match.hota_curve(label).counts if with_hota else None
            rows.append(
                {
                    "scene": scene,
                    "stream_id": stream_id,
                    "num_frames": len(stream),
                    "suite": self._suite,
                    "label": label,
                    "class_name": self._class_names[label],
                    "score_threshold": score_threshold,
                    **match.clear_mot_counts(label).model_dump(),
                    **{name: identity.get(name) for name in IdentityCounts.model_fields},
                    **{
                        TrackingCountsTable.hota_column(name): None
                        if curve is None
                        else [getattr(counts, name) for counts in curve]
                        for name in HotaCounts.model_fields
                    },
                }
            )
        self._writer.append(
            TrackingCountsTable,
            {name: pa.array([row[name] for row in rows]) for name in rows[0]},
        )

    def append_matches(self, match: TrackingStreamMatch) -> None:
        """Write one row of ``tracking_matches`` for every box of a stream, a matched pair in one.

        Args:
            match: Match of the stream.
        """
        frame_rows = [
            _MatchRows.from_match(label, frame)
            for label, frames in match.classes.items()
            for frame in frames
        ]
        if not frame_rows:
            return
        rows = _MatchRows(*(np.concatenate(column) for column in zip(*frame_rows, strict=True)))
        no_gt, no_pred = ~rows.has_gt, ~rows.has_pred
        self._writer.append(
            TrackingMatchesTable,
            {
                **self._frames.columns_of(rows.frame_id.tolist()),
                "suite": pa.array([self._suite] * len(no_gt)),
                "label": pa.array(rows.label),
                "class_name": pa.array([self._class_names[label] for label in rows.label]),
                "status": pa.array(rows.status),
                "gt_id": pa.array(rows.gt_id, mask=no_gt),
                "pred_id": pa.array(rows.pred_id, mask=no_pred),
                "instance_id": pa.array(rows.instance_id, mask=no_gt),
                "track_id": pa.array(rows.track_id, mask=no_pred),
                "score": pa.array(rows.score, mask=no_pred),
                "distance": pa.array(rows.distance, mask=no_gt | no_pred),
                "id_switch": pa.array(rows.id_switch),
                "fragmentation": pa.array(rows.fragmentation),
            },
        )
