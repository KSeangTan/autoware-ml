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

"""Writer of the result files of one rank."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from autoware_ml.metrics.results.schemas import (
    FORMAT_VERSION,
    RankMarker,
    ResultTable,
    table_schema,
)
from autoware_ml.metrics.base import EvalStage


class ResultWriter:
    """Writes the tables of one rank, so a reader never takes an unfinished file for a whole one.

    Every table is written under a temporary name. :meth:`finish` closes the files, renames them
    and writes the marker of the rank last. Every declared table gets a file, one without rows
    included.
    """

    # Rows buffered by append() before they go to disk
    APPEND_ROWS = 200_000

    def __init__(
        self,
        directory: Path,
        stage: EvalStage,
        rank: int,
        world_size: int,
        tables: Sequence[ResultTable],
        match_thresholds: Sequence[float],
    ) -> None:
        """Delete what an earlier attempt of this rank left behind and open the files.

        Args:
            directory: Folder of the evaluation, shared by the ranks.
            stage: Evaluation stage.
            rank: This rank.
            world_size: Number of ranks.
            tables: Tables this evaluation writes, the same on every rank.
            match_thresholds: Thresholds ``detection_matches`` holds the match columns of.
        """
        self.directory = directory
        self.stage = stage
        self.rank = rank
        self.world_size = world_size
        self._match_thresholds = tuple(match_thresholds)
        directory.mkdir(parents=True, exist_ok=True)
        self._delete_stale_files()
        self._schemas = {table: table_schema(table, match_thresholds) for table in tables}
        self._files = {
            table: pq.ParquetWriter(self._temporary_path(table), schema, compression="zstd")
            for table, schema in self._schemas.items()
        }
        self._num_rows = dict.fromkeys(tables, 0)
        self._pending: dict[ResultTable, list[pa.Table]] = {table: [] for table in tables}

    def _path(self, table: ResultTable) -> Path:
        return self.directory / table.file_name(self.stage, self.rank)

    def _temporary_path(self, table: ResultTable) -> Path:
        return self.directory / f".{table.file_name(self.stage, self.rank)}.tmp"

    def _delete_stale_files(self) -> None:
        """Delete the files of this rank, and on rank 0 those of ranks that no longer exist.

        A resumed run can repeat an evaluation in the same folder, with fewer ranks even.
        """
        ranks = [self.rank]
        if self.rank == 0:
            markers = self.directory.glob(RankMarker.file_name("*"))
            written = [int(marker.stem.removeprefix("rank_")) for marker in markers]
            ranks += [rank for rank in written if rank >= self.world_size]
        for rank in ranks:
            # The marker first: without it nobody takes the remaining files for complete
            (self.directory / RankMarker.file_name(rank)).unlink(missing_ok=True)
            for table in ResultTable:
                (self.directory / table.file_name(self.stage, rank)).unlink(missing_ok=True)

    @property
    def tables(self) -> tuple[ResultTable, ...]:
        """Tables this evaluation writes."""
        return tuple(self._schemas)

    @property
    def match_thresholds(self) -> tuple[float, ...]:
        """Thresholds ``detection_matches`` holds the match columns of."""
        return self._match_thresholds

    def write(self, table: ResultTable, columns: Mapping[str, pa.Array]) -> None:
        """Write rows as row groups of their own.

        The reader skips the row groups of other classes and windows, so the rows of one call
        should share them.

        Args:
            table: Table the rows belong to.
            columns: The columns of the table. Nullable columns may be left out.
        """
        self._write_rows(table, self._to_rows(table, columns))

    def append(self, table: ResultTable, columns: Mapping[str, pa.Array]) -> None:
        """Write rows that come in small pieces, buffered into larger row groups.

        Args:
            table: Table the rows belong to.
            columns: The columns of the table. Nullable columns may be left out.
        """
        pending = self._pending[table]
        pending.append(self._to_rows(table, columns))
        if sum(rows.num_rows for rows in pending) >= self.APPEND_ROWS:
            self._flush(table)

    def _to_rows(self, table: ResultTable, columns: Mapping[str, pa.Array]) -> pa.Table:
        schema = self._schemas[table]
        unknown = sorted(set(columns) - set(schema.names))
        missing = sorted(
            field.name for field in schema if not field.nullable and field.name not in columns
        )
        if unknown or missing:
            raise ValueError(f"Table {table.value} misses {missing} and does not hold {unknown}.")
        num_rows = len(next(iter(columns.values())))
        return pa.table(
            [
                columns[field.name].cast(field.type)
                if field.name in columns
                else pa.nulls(num_rows, field.type)
                for field in schema
            ],
            schema=schema,
        )

    def _write_rows(self, table: ResultTable, rows: pa.Table) -> None:
        if rows.num_rows == 0:
            return
        self._files[table].write_table(rows)
        self._num_rows[table] += rows.num_rows

    def _flush(self, table: ResultTable) -> None:
        pending = self._pending[table]
        if pending:
            self._write_rows(
                table, pa.concat_tables(pending, promote_options="none").combine_chunks()
            )
            pending.clear()

    def finish(self, epoch: int, global_step: int) -> None:
        """Complete the files and write the marker of the rank.

        Args:
            epoch: Training epoch of the evaluated weights.
            global_step: Optimizer step of the evaluated weights.
        """
        for table, file in self._files.items():
            self._flush(table)
            file.close()
            self._temporary_path(table).rename(self._path(table))
        marker = RankMarker(
            format_version=FORMAT_VERSION,
            stage=self.stage,
            rank=self.rank,
            world_size=self.world_size,
            epoch=epoch,
            global_step=global_step,
            num_rows=self._num_rows,
        )
        path = self.directory / RankMarker.file_name(self.rank)
        temporary_path = path.with_name(f".{path.name}.tmp")
        temporary_path.write_text(marker.model_dump_json(indent=2) + "\n")
        temporary_path.rename(path)
