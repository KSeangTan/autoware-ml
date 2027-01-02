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

"""Reader of the result files of every rank."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from jaxtyping import Bool

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.detection3d.schemas import DetectionMatchesTable
from autoware_ml.metrics.results.schemas import FORMAT_VERSION, FramesTable, RankMarker, ResultTable
from autoware_ml.metrics.segmentation3d.schemas import (
    SegmentationCountsTable,
    SegmentationStatsTable,
)
from autoware_ml.metrics.tracking3d.schemas import TrackingCountsTable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MatchBucket:
    """The rows of ``detection_matches`` that share a suite, a slice and a range window.

    Attributes:
        suite: Log prefix of the suite.
        slice_name: Name of the filter, empty for the whole scene.
        window: Suffix of the range window, empty for the unclipped one.
    """

    suite: str
    slice_name: str
    window: str


# Bucket and class of a row group
_GroupKey = tuple[MatchBucket, int]


class ResultReader:
    """Reads the files of every rank as one table, one class and window at a time.

    Opening the folder checks that every rank finished, that no frame is missing and that no
    frame counts twice. A plain distributed sampler repeats up to one frame less than the number
    of ranks to give every rank as many, and the reader keeps the copy of the lowest rank.
    """

    def __init__(
        self, directory: Path, stage: EvalStage, world_size: int, num_expected_frames: int | None
    ) -> None:
        """Check the folder and index the row groups of the matches.

        Args:
            directory: Folder of the evaluation.
            stage: Evaluation stage.
            world_size: Number of ranks that wrote into the folder.
            num_expected_frames: Frames of the evaluated split, ``None`` when the evaluation is
                limited to some of its batches.

        Raises:
            FileNotFoundError: If a rank has not finished its files.
            ValueError: If the files are of another format or evaluation, or if a frame is
                missing or counted twice.
        """
        self.directory = directory
        self.stage = stage
        self.world_size = world_size
        self._markers = [self._read_marker(rank) for rank in range(world_size)]
        # Last scored frame of every rank, in the order the rank evaluated them
        self._last_scored: list[int | None] = []
        self._frames, self._repeated = self._read_frames(num_expected_frames)
        self._match_files: list[pq.ParquetFile] = []
        self._row_groups: dict[_GroupKey, list[tuple[int, int]]] = {}
        if DetectionMatchesTable.name in self._markers[0].num_rows:
            self._index_matches()

    def _read_marker(self, rank: int) -> RankMarker:
        path = self.directory / RankMarker.file_name(rank)
        if not path.exists():
            raise FileNotFoundError(
                f"Rank {rank} of {self.world_size} has no finished results in {self.directory}. "
                "The ranks have to write to a file system they share."
            )
        marker = RankMarker.model_validate_json(path.read_text())
        expected = (FORMAT_VERSION, self.stage, rank, self.world_size)
        found = (marker.format_version, marker.stage, marker.rank, marker.world_size)
        if found != expected:
            raise ValueError(
                f"{path} describes (format, stage, rank, world size) {found}, expected {expected}."
            )
        return marker

    def _open(self, table: type[ResultTable], rank: int) -> pq.ParquetFile:
        """Open one file and check that it holds the rows its rank wrote."""
        path = self.directory / table.file_name(self.stage, rank)
        file = pq.ParquetFile(path)
        expected = self._markers[rank].num_rows[table.name]
        if file.metadata.num_rows != expected:
            raise ValueError(f"{path} holds {file.metadata.num_rows} rows, rank wrote {expected}.")
        return file

    def _read_frames(self, num_expected_frames: int | None) -> tuple[pa.Table, list[pa.Array]]:
        """Read the frames of every rank and find the ones an earlier rank holds already.

        Returns:
            The frames without repeated ones, and per rank the ids of its repeated frames.
        """
        tables = [self._open(FramesTable, rank).read() for rank in range(self.world_size)]
        seen = np.zeros(0, dtype=np.int64)
        kept: list[pa.Table] = []
        repeated: list[pa.Array] = []
        for rank, table in enumerate(tables):
            frame_ids = table["frame_id"].to_numpy()
            if len(np.unique(frame_ids)) != len(frame_ids):
                raise ValueError(f"Rank {rank} evaluated a frame twice, see {self.directory}.")
            scored = frame_ids[table["scored"].to_numpy().astype(bool)]
            self._last_scored.append(int(scored[-1]) if len(scored) else None)
            is_repeated = np.isin(frame_ids, seen)
            repeated.append(pa.array(frame_ids[is_repeated]))
            kept.append(table.filter(pa.array(~is_repeated)))
            seen = np.union1d(seen, frame_ids)
        num_repeated = sum(len(ids) for ids in repeated)
        if num_repeated >= self.world_size:
            raise ValueError(
                f"{num_repeated} frames were evaluated by several of {self.world_size} ranks, a "
                "sampler repeats fewer frames than there are ranks. The ranks do not share the "
                "split."
            )
        if num_repeated:
            logger.info("Left out %d frame(s) the sampler gave to two ranks.", num_repeated)
        if num_expected_frames is not None and len(seen) != num_expected_frames:
            raise ValueError(
                f"The ranks evaluated {len(seen)} of the {num_expected_frames} frames of the split."
            )
        return pa.concat_tables(kept, promote_options="permissive"), repeated

    def _index_matches(self) -> None:
        """Note which row groups hold which bucket and class, from the statistics of the files."""
        for rank in range(self.world_size):
            file = self._open(DetectionMatchesTable, rank)
            self._match_files.append(file)
            columns = [file.schema_arrow.get_field_index(name) for name in _GROUP_COLUMNS]
            for index in range(file.metadata.num_row_groups):
                group = file.metadata.row_group(index)
                suite, slice_name, window, label = (
                    self._only_value(group.column(column)) for column in columns
                )
                key = (MatchBucket(suite, slice_name, window), int(label))
                self._row_groups.setdefault(key, []).append((rank, index))

    @staticmethod
    def _only_value(column: pq.ColumnChunkMetaData) -> str | int:
        statistics = column.statistics
        if statistics is None or statistics.min != statistics.max:
            raise ValueError(f"A row group mixes several values of {column.path_in_schema}.")
        return statistics.min

    @property
    def frames(self) -> pa.Table:
        """The evaluated frames, every frame once."""
        return self._frames

    def num_scored_frames(
        self, covered_slice: str | None = None, ttc_suite: str | None = None
    ) -> int:
        """Number of frames the metrics count.

        Args:
            covered_slice: Filtered slice, as ``<suite>/<slice>``, that has to cover the frame.
                ``None`` counts the whole scene.
            ttc_suite: Suite whose collision provider has to cover the frame, ``None`` for any
                frame.

        Returns:
            The number of frames.
        """
        counted = self._frames["scored"].to_numpy().astype(bool)
        if covered_slice is not None:
            counted = counted & _lists_with(self._frames["covered_slices"], covered_slice)
        if ttc_suite is not None:
            counted = counted & _lists_with(self._frames["ttc_suites"], ttc_suite)
        return int(counted.sum())

    def labels(self, bucket: MatchBucket) -> Sequence[int]:
        """Classes with a box in a bucket.

        Args:
            bucket: The bucket.

        Returns:
            The class indices, ascending.
        """
        return sorted(label for key, label in self._row_groups if key == bucket)

    def read_matches(self, bucket: MatchBucket, label: int, columns: Sequence[str]) -> pa.Table:
        """Read the boxes of one class in a bucket.

        Args:
            bucket: The bucket.
            label: Class index.
            columns: Columns to read, next to ``frame_id``.

        Returns:
            The rows of every rank, without the rows of repeated frames.
        """
        names = ["frame_id"] + list(columns)
        groups: dict[int, list[int]] = {}
        for rank, index in self._row_groups.get((bucket, label), ()):
            groups.setdefault(rank, []).append(index)
        tables = [self._match_files[0].schema_arrow.empty_table().select(names)]
        for rank, indices in groups.items():
            table = self._match_files[rank].read_row_groups(indices, columns=names)
            tables.append(self._without_repeated(rank, table).select(names))
        return pa.concat_tables(tables)

    def _without_repeated(self, rank: int, table: pa.Table) -> pa.Table:
        """Drop the rows of frames an earlier rank holds already. A row without a frame stays."""
        repeated = self._repeated[rank]
        if not len(repeated):
            return table
        return table.filter(pc.invert(pc.is_in(table["frame_id"], value_set=repeated)))

    def read_tracking_counts(self, suite: str) -> pa.Table:
        """Read the counts of every stream of a tracking suite.

        Args:
            suite: Log prefix of the suite.

        Returns:
            The rows of every rank.

        Raises:
            ValueError: If two ranks evaluated the same frame. The counts of a stream cannot leave
                a single frame out.
        """
        num_repeated = sum(len(ids) for ids in self._repeated)
        if num_repeated:
            raise ValueError(
                f"{num_repeated} frame(s) were evaluated by two ranks, which counts them twice in "
                "the tracking metrics. The sampler of a streaming datamodule serves every frame "
                "once."
            )
        tables = []
        for rank in range(self.world_size):
            with self._open(TrackingCountsTable, rank) as file:
                table = file.read()
            tables.append(table.filter(pc.equal(table["suite"], suite)))
        return pa.concat_tables(tables)

    def read_segmentation_counts(self, suite: str) -> pa.Table:
        """Add up the confusion matrices of every frame of a segmentation suite.

        Args:
            suite: Log prefix of the suite.

        Returns:
            The points per ``slice``, ``window``, ``gt_label`` and ``pred_label``. A cell can have
            several rows, which add up.
        """
        keys = ["slice", "window", "gt_label", "pred_label"]
        table_schema = SegmentationCountsTable().schema()
        suite_column = table_schema.get_field_index("suite")
        schema = pa.schema([table_schema.field(name) for name in keys + ["num_points"]])
        sums = [schema.empty_table()]
        for rank in range(self.world_size):
            with self._open(SegmentationCountsTable, rank) as file:
                for index in range(file.metadata.num_row_groups):
                    group = file.metadata.row_group(index)
                    if self._only_value(group.column(suite_column)) != suite:
                        continue
                    table = file.read_row_group(index, columns=["frame_id"] + keys + ["num_points"])
                    summed = (
                        self._without_repeated(rank, table)
                        .group_by(keys)
                        .aggregate([("num_points", "sum")])
                    )
                    sums.append(
                        summed.rename_columns(
                            [name.removesuffix("_sum") for name in summed.column_names]
                        )
                        .select(schema.names)
                        .cast(schema)
                    )
        return pa.concat_tables(sums)

    def read_segmentation_stats(self, suite: str) -> pa.Table:
        """Read the sums of the point metrics of a segmentation suite.

        Args:
            suite: Log prefix of the suite.

        Returns:
            The rows of every rank, which add up, without the rows of repeated frames.

        Raises:
            ValueError: If a repeated frame is not the last one of its rank. The sums of a rank
                only tell its last frame apart.
        """
        scored = pc.filter(self._frames["frame_id"], self._frames["scored"])
        tables = []
        for rank in range(self.world_size):
            repeated = self._repeated[rank]
            counted = repeated.filter(pc.is_in(repeated, value_set=scored)).to_pylist()
            if any(frame_id != self._last_scored[rank] for frame_id in counted):
                raise ValueError(
                    f"Rank {rank} evaluated the frames {counted} of another rank before its last "
                    "frame, which counts them twice in the point metrics. A distributed sampler "
                    "repeats a frame at the end of a rank only."
                )
            with self._open(SegmentationStatsTable, rank) as file:
                table = file.read()
            table = table.filter(pc.equal(table["suite"], suite))
            tables.append(self._without_repeated(rank, table))
        return pa.concat_tables(tables)

    def close(self) -> None:
        """Close the files."""
        for file in self._match_files:
            file.close()


def _lists_with(column: pa.ChunkedArray, value: str) -> Bool[np.ndarray, " num_rows"]:
    """Which lists of a column hold a value."""
    return np.array([value in values for values in column.to_pylist()], dtype=bool)


_GROUP_COLUMNS = ("suite", "slice", "window", "label")
