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

"""One evaluation that goes through result files, from the first batch to the reports."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from itertools import zip_longest
from pathlib import Path

from autoware_ml.metrics.base import EvalStage, MetricSuite
from autoware_ml.metrics.detection3d.box_tables import BoxTableWriter
from autoware_ml.metrics.detection3d.schemas import BoxPredictionsTable
from autoware_ml.metrics.detection3d.suite import Detection3DMetricSuite
from autoware_ml.metrics.eval_output import EvalOutput
from autoware_ml.metrics.report import MetricReport
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.rank_exchange import RankExchange
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.schemas import ResultTable
from autoware_ml.metrics.results.suite import StoredResultSuite
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.metrics.segmentation3d.point_table import PointTableWriter
from autoware_ml.metrics.segmentation3d.schemas import SegmentationPointsTable
from autoware_ml.metrics.segmentation3d.stored_suite import StoredSegmentationSuite
from autoware_ml.models.detection3d.task_modules.streaming import StreamContinuity

logger = logging.getLogger(__name__)


class ResultRecorder:
    """Writes the files of this rank during an evaluation and turns all files into reports.

    Every rank evaluates its own frames and writes its own files. Rank 0 waits for all of them,
    computes the metrics from the files alone and hands the reports to every rank.
    """

    def __init__(
        self,
        directory: Path,
        stage: EvalStage,
        suites: Sequence[MetricSuite],
        tables: Sequence[ResultTable],
        exchange: RankExchange,
        stream_continuity: StreamContinuity | None,
        point_table_scenes: Sequence[str] = (),
    ) -> None:
        """Open the files of this rank.

        Args:
            directory: Folder of the evaluation, the same on every rank.
            stage: Evaluation stage.
            suites: Suites of the stage.
            tables: Tables to write, each once with the columns of every suite.
            exchange: Steps the ranks take together.
            stream_continuity: Rule by which the model keeps its memory from one frame to the
                next, ``None`` unless every batch position streams scene after scene.
            point_table_scenes: Scenes whose points are written, when the tables hold points.
        """
        self.directory = directory
        self._stage = stage
        self._suites = self.stored_suites(suites)
        self._exchange = exchange
        self._frames = FrameLog(stream_continuity)
        self._writer = ResultWriter(
            directory,
            stage,
            exchange.rank,
            exchange.world_size,
            tables,
        )
        box_class_names = next(
            (suite.class_names for suite in suites if isinstance(suite, Detection3DMetricSuite)),
            None,
        )
        self._box_writer = BoxTableWriter(self._writer, box_class_names)
        point_class_names = next(
            (suite.class_names for suite in suites if isinstance(suite, StoredSegmentationSuite)),
            None,
        )
        self._point_writer = PointTableWriter(self._writer, point_class_names, point_table_scenes)

    @staticmethod
    def stored_suites(suites: Iterable[MetricSuite]) -> Sequence[StoredResultSuite]:
        """The suites that go through the result files.

        Args:
            suites: Suites of a stage.

        Returns:
            The suites whose metrics read only what the files hold.
        """
        return [s for s in suites if isinstance(s, StoredResultSuite) and s.stores_results]

    def update(self, eval_output: EvalOutput) -> None:
        """Note the frames of a batch and write their boxes and points when asked to.

        Args:
            eval_output: The eval output of the batch.

        Raises:
            ValueError: If the batch carries neither detection nor segmentation frames, or not as
                many of one as of the other.
        """
        detection, segmentation = eval_output.detection3d, eval_output.segmentation3d
        if detection is None and segmentation is None:
            raise ValueError(
                "The result files need the detection3d or the segmentation3d frames of the eval "
                "output, it carries neither."
            )
        if detection is not None and segmentation is not None:
            num_frames = (len(detection.frames), len(segmentation.frames))
            if num_frames[0] != num_frames[1]:
                raise ValueError(
                    f"The eval output carries {num_frames[0]} detection and {num_frames[1]} "
                    "segmentation frames, the tasks have to evaluate the same frames."
                )
        boxes, points = [], []
        for lane, (box_frame, point_frame) in enumerate(
            zip_longest(
                () if detection is None else detection.frames,
                () if segmentation is None else segmentation.frames,
            )
        ):
            record = self._frames.add(lane, box_frame, point_frame)
            if record is None:
                continue
            if box_frame is not None:
                boxes.append((record, box_frame))
            if point_frame is not None:
                points.append((record, point_frame))
        if BoxPredictionsTable in self._writer.tables:
            self._box_writer.append(boxes)
        if SegmentationPointsTable in self._writer.tables:
            self._point_writer.append(points)

    def reports(
        self, epoch: int, global_step: int, num_expected_frames: int | None
    ) -> Mapping[str, MetricReport]:
        """Write the files of this rank, wait for the others and compute the metrics on rank 0.

        Args:
            epoch: Training epoch of the evaluated weights.
            global_step: Optimizer step of the evaluated weights.
            num_expected_frames: Frames of the evaluated split, ``None`` when the evaluation is
                limited to some of its batches.

        Returns:
            The report of every suite that stores results by its prefix, the same on every rank.
        """
        start = time.monotonic()
        self._exchange.on_every_rank(lambda: self._write_files(epoch, global_step))
        written = time.monotonic()
        reports = self._exchange.on_rank_zero(lambda: self._read_reports(num_expected_frames))
        logger.info(
            "Evaluated %s: matching and writing on every rank took %.1f s, the metrics on rank 0 "
            "%.1f s.",
            self.directory,
            written - start,
            time.monotonic() - written,
        )
        return reports

    def _write_files(self, epoch: int, global_step: int) -> None:
        for suite in self._suites:
            suite.compute_local(self._writer, self._frames)
        self._frames.write(self._writer)
        self._writer.finish(epoch, global_step)

    def _read_reports(self, num_expected_frames: int | None) -> Mapping[str, MetricReport]:
        reader = ResultReader(
            self.directory, self._stage, self._exchange.world_size, num_expected_frames
        )
        reports = {suite.prefix: suite.finalize(reader) for suite in self._suites}
        reader.close()
        return reports
