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

"""Tables of the result files that hold segmentations."""

from __future__ import annotations

from collections.abc import Sequence

import pyarrow as pa

from autoware_ml.metrics.results.schemas import NAME_TYPE, FrameRowTable, ResultTable


class SegmentationCountsTable(FrameRowTable):
    """Confusion matrix of every frame, one row per cell that holds a point."""

    name = "segmentation_counts"

    def _fields(self) -> Sequence[pa.Field]:
        return (
            pa.field("suite", NAME_TYPE, nullable=False),
            # Empty for the whole scene and for the unclipped window
            pa.field("slice", NAME_TYPE, nullable=False),
            pa.field("window", NAME_TYPE, nullable=False),
            # Trained classes, in a suite that reports behaviour groups as well
            pa.field("gt_label", pa.int32(), nullable=False),
            pa.field("gt_class", NAME_TYPE, nullable=False),
            pa.field("pred_label", pa.int32(), nullable=False),
            pa.field("pred_class", NAME_TYPE, nullable=False),
            pa.field("num_points", pa.int64(), nullable=False),
        )


class SegmentationStatsTable(ResultTable):
    """Sums the point metrics build their values from, one row per sum.

    A rank adds up its frames, so the table does not grow with the split. A sampler that repeats
    frames to give every rank as many can only repeat the last frame of a rank, so the sums of that
    frame have rows of their own, which the reader can leave out.
    """

    name = "segmentation_stats"

    def schema(self) -> pa.Schema:
        """Columns that name the sum, then its values."""
        return pa.schema(
            (
                # The last frame of the rank, null for the sums of all frames before it
                pa.field("frame_id", pa.int64()),
                pa.field("suite", NAME_TYPE, nullable=False),
                # "grouped" for the behaviour groups, empty for the trained classes
                pa.field("view", NAME_TYPE, nullable=False),
                pa.field("slice", NAME_TYPE, nullable=False),
                pa.field("window", NAME_TYPE, nullable=False),
                pa.field("metric", NAME_TYPE, nullable=False),
                pa.field("statistic", NAME_TYPE, nullable=False),
                # Shape of the sum, empty for a single number, and its values in row-major order
                pa.field("shape", pa.list_(pa.int32()), nullable=False),
                pa.field("values", pa.list_(pa.float64()), nullable=False),
            )
        )


class SegmentationPointsTable(FrameRowTable):
    """Every point of the frames of some scenes, with its predicted and its true class."""

    name = "segmentation_points"

    def _fields(self) -> Sequence[pa.Field]:
        return (
            # Row of the point among the evaluated points of its frame
            pa.field("point_id", pa.int32(), nullable=False),
            pa.field("x", pa.float32(), nullable=False),
            pa.field("y", pa.float32(), nullable=False),
            pa.field("z", pa.float32(), nullable=False),
            pa.field("gt_label", pa.int32(), nullable=False),
            # Null for a label outside the classes, such as the ignore index
            pa.field("gt_class", NAME_TYPE),
            pa.field("pred_label", pa.int32(), nullable=False),
            pa.field("pred_class", NAME_TYPE),
            # Probability of the predicted class, null for a model without scores
            pa.field("confidence", pa.float32()),
        )
