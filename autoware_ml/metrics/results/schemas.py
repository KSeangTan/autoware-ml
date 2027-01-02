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

"""Base of the tables of the result files, and what the tables of every task share.

Every rank writes one Parquet file per table, ``<table>_<split>_rank_<n>.parquet``, and the marker
``rank_<n>.json`` once all of them are complete. A task keeps its tables in a ``schemas`` module in
its own folder, as :mod:`autoware_ml.metrics.detection3d.schemas` does.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import ClassVar, Self

import pyarrow as pa
from pydantic import BaseModel, ConfigDict

from autoware_ml.metrics.base import EvalStage

# Raised whenever a column is added, removed or changes its meaning. The reader refuses files of
# another version.
FORMAT_VERSION = 4

# Type of a text column whose values repeat
NAME_TYPE = pa.dictionary(pa.int32(), pa.string())


class ResultTable(ABC):
    """A table a rank writes, one file each.

    The class names the table, for the writer and the reader alike. An object also knows the
    columns of one evaluation, which can depend on the metrics that read them.

    Attributes:
        name: Name of the table, the start of its file names.
    """

    name: ClassVar[str]

    @classmethod
    def file_name(cls, stage: EvalStage, rank: int) -> str:
        """Name of the file one rank writes this table to.

        Args:
            stage: Evaluation stage.
            rank: Rank writing the file.

        Returns:
            The file name.
        """
        return f"{cls.name}{cls._file_suffix(stage, rank)}"

    @staticmethod
    def files_of_rank(directory: Path, stage: EvalStage, rank: int) -> Sequence[Path]:
        """Files of every table one rank completed.

        Args:
            directory: Folder of the evaluation.
            stage: Evaluation stage.
            rank: Rank that wrote the files.

        Returns:
            The paths.
        """
        return list(directory.glob(f"*{ResultTable._file_suffix(stage, rank)}"))

    @staticmethod
    def _file_suffix(stage: EvalStage, rank: int) -> str:
        return f"_{stage.value}_rank_{rank}.parquet"

    @abstractmethod
    def schema(self) -> pa.Schema:
        """Columns of the table."""

    def merge(self, other: Self) -> Self:
        """The table that holds the columns of two suites.

        Args:
            other: The same table of another suite.

        Returns:
            The table, this one unless its columns depend on the suite.
        """
        return self


class FrameRowTable(ResultTable):
    """A table whose rows describe a frame or a box of it.

    Every such table repeats the columns of the frame, so a file can be read without the others.

    Attributes:
        FRAME_FIELDS: Identity of the frame, the first columns. ``frame_id`` is the index of the
            frame in the evaluated split. The other columns are null when the dataset attaches no
            frame metadata, and ``stream_id`` is null as well for a model that does not stream.
    """

    FRAME_FIELDS: ClassVar[tuple[pa.Field, ...]] = (
        pa.field("frame_id", pa.int64(), nullable=False),
        pa.field("scene", NAME_TYPE),
        pa.field("stream_id", pa.int64()),
        pa.field("timestamp", pa.float64()),
    )

    def schema(self) -> pa.Schema:
        """Columns of the frame, then those of the table."""
        return pa.schema(list(self.FRAME_FIELDS) + list(self._fields()))

    @abstractmethod
    def _fields(self) -> Sequence[pa.Field]:
        """Columns after the columns of the frame."""


class FramesTable(FrameRowTable):
    """Every evaluated frame, with or without boxes or points."""

    name = "frames"

    def _fields(self) -> Sequence[pa.Field]:
        return (
            # False for a frame between key frames, which no metric counts
            pa.field("scored", pa.bool_(), nullable=False),
            # Null for a model that predicts no boxes
            pa.field("num_predictions", pa.int32()),
            pa.field("num_gt", pa.int32()),
            # Null for a model that segments no points
            pa.field("num_points", pa.int32()),
            # Filtered slices that cover the frame, as "<suite>/<slice>"
            pa.field("covered_slices", pa.list_(pa.string()), nullable=False),
            # Suites whose collision provider has a map of the scene
            pa.field("ttc_suites", pa.list_(pa.string()), nullable=False),
            # Row-major 4x4 pose of the frame in the map. Not a fixed-size list, Parquet cannot read
            # one back that holds nulls.
            pa.field("ego_pose", pa.list_(pa.float32())),
            pa.field("map_path", NAME_TYPE),
        )


class MatchStatus(str, Enum):
    """Outcome of one box at one match threshold, or of a matched pair in the tracking."""

    TRUE_POSITIVE = "TP"
    FALSE_POSITIVE = "FP"
    # A prediction on a ground truth box the suite ignores, neither a true nor a false positive
    IGNORED = "ignored"
    MATCHED = "matched"
    FALSE_NEGATIVE = "FN"


class RankMarker(BaseModel):
    """
    Content of ``rank_<n>.json``, which a rank writes last, so its presence means its files are
    complete.

    Attributes:
      format_version: :data:`FORMAT_VERSION` of the files.
      stage: Evaluation stage.
      rank: Rank that wrote the files.
      world_size: Number of ranks of the evaluation.
      epoch: Training epoch of the evaluated weights, 0 in a test run.
      global_step: Optimizer step of the evaluated weights, 0 in a test run.
      num_rows: Rows of every table the rank wrote, by table name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: int
    stage: EvalStage
    rank: int
    world_size: int
    epoch: int
    global_step: int
    num_rows: dict[str, int]

    @staticmethod
    def file_name(rank: int) -> str:
        """Name of the marker of one rank.

        Args:
            rank: Rank writing the marker.

        Returns:
            The file name.
        """
        return f"rank_{rank}.json"
