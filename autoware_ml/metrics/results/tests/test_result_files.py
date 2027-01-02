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

"""Unit tests for the files a rank writes and the checks rank 0 makes on them."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet as pq
import torch
from pydantic import ValidationError

from autoware_ml.metrics.base import EvalStage
from autoware_ml.metrics.results.config import EvaluationConfig
from autoware_ml.metrics.results.frame_log import FrameLog
from autoware_ml.metrics.results.reader import ResultReader
from autoware_ml.metrics.results.retention import prune_validation_folders
from autoware_ml.metrics.results.schemas import MatchLayout, ResultTable
from autoware_ml.metrics.results.writer import ResultWriter
from autoware_ml.models.detection3d.task_modules.streaming import StreamContinuity
from autoware_ml.metrics.tests.eval_output_fixtures import (
    detection_frame,
    empty_prediction,
    frame_meta,
)

_NO_BOXES = (torch.zeros((0, 7)), torch.zeros(0, dtype=torch.long))


class ResultFilesTestCase(unittest.TestCase):
    """Shared fixtures: a folder and ranks that evaluate frames without boxes."""

    def setUp(self) -> None:
        """Create the folder."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name) / "val_step_10"

    def write_rank(self, rank: int, world_size: int, frame_ids: Sequence[int]) -> None:
        """Write the files of one rank that evaluated some empty frames."""
        writer = ResultWriter(
            self.directory,
            EvalStage.VAL,
            rank,
            world_size,
            [ResultTable.FRAMES, ResultTable.DETECTION_MATCHES],
            MatchLayout(thresholds=(0.5,)),
        )
        frames = FrameLog(stream_continuity=None)
        for frame_id in frame_ids:
            frames.add(0, detection_frame(empty_prediction(), *_NO_BOXES, frame_id=frame_id))
        frames.write(writer)
        writer.finish(epoch=1, global_step=10)

    def read(self, world_size: int, num_expected_frames: int | None) -> ResultReader:
        """Open the folder as rank 0 does."""
        return ResultReader(self.directory, EvalStage.VAL, world_size, num_expected_frames)


class TestFrameCheck(ResultFilesTestCase):
    """No frame is missing and no frame counts twice."""

    def test_frames_of_every_rank_are_joined(self) -> None:
        """
        Input: two ranks that share five frames without a single box, one rank holds none.
        Expected: every frame is counted, though no file holds a box of it.
        """
        self.write_rank(0, 2, [0, 1, 2, 3, 4])
        self.write_rank(1, 2, [])
        self.assertEqual(self.read(2, 5).num_scored_frames(), 5)

    def test_frame_repeated_by_the_sampler_counts_once(self) -> None:
        """
        Input: three frames on two ranks, the sampler repeats frame 0 to fill the second rank.
        Expected: three frames are counted.
        """
        self.write_rank(0, 2, [0, 2])
        self.write_rank(1, 2, [1, 0])
        self.assertEqual(self.read(2, 3).num_scored_frames(), 3)

    def test_ranks_that_evaluate_the_same_frames_are_refused(self) -> None:
        """
        Input: two ranks that both evaluated the whole split.
        Expected: an error, a sampler repeats fewer frames than there are ranks.
        """
        self.write_rank(0, 2, [0, 1, 2])
        self.write_rank(1, 2, [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "do not share the split"):
            self.read(2, 3)

    def test_missing_frame_is_refused(self) -> None:
        """
        Input: two of three frames, once as a whole split and once as a limited evaluation.
        Expected: an error for the split, none when only some batches were meant to run.
        """
        self.write_rank(0, 1, [0, 2])
        with self.assertRaisesRegex(ValueError, "2 of the 3 frames"):
            self.read(1, 3)
        self.assertEqual(self.read(1, None).num_scored_frames(), 2)

    def test_frame_evaluated_twice_on_a_rank_is_refused(self) -> None:
        """
        Input: the same frame twice on one rank, and a frame without an index.
        Expected: an error while the rank evaluates.
        """
        with self.assertRaisesRegex(ValueError, "evaluated twice"):
            self.write_rank(0, 1, [4, 4])
        with self.assertRaisesRegex(ValueError, "sample_indices"):
            self.write_rank(0, 1, [None])

    def test_padding_and_frames_between_key_frames_are_not_scored(self) -> None:
        """
        Input: a key frame, a frame between key frames and a padding slot repeating the latter.
        Expected: the log holds two frames and scores one, both lanes stream scene "a".
        """
        frames = FrameLog(stream_continuity=StreamContinuity())
        for key_frame, is_padding, frame_id in (
            (True, False, 7),
            (False, False, 8),
            (False, True, 8),
        ):
            frames.add(
                0,
                detection_frame(
                    empty_prediction(),
                    *_NO_BOXES,
                    meta=frame_meta("map.osm", scene_token="a", timestamp=float(frame_id)),
                    key_frame=key_frame,
                    is_padding=is_padding,
                    frame_id=frame_id,
                ),
            )
        writer = ResultWriter(
            self.directory, EvalStage.VAL, 0, 1, [ResultTable.FRAMES], MatchLayout()
        )
        frames.write(writer)
        writer.finish(epoch=0, global_step=0)

        rows = pq.read_table(self.directory / "frames_val_rank_0.parquet").to_pylist()
        self.assertEqual(
            [(row["frame_id"], row["scored"]) for row in rows], [(7, True), (8, False)]
        )
        self.assertEqual({(row["scene"], row["stream_id"]) for row in rows}, {("a", 0)})
        self.assertEqual(rows[0]["ego_pose"], torch.eye(4).flatten().tolist())
        self.assertEqual(rows[0]["map_path"], "map.osm")


class TestUnfinishedFiles(ResultFilesTestCase):
    """Rank 0 reads complete files of this evaluation only."""

    def test_rank_without_finished_files_is_named(self) -> None:
        """
        Input: two ranks of which only rank 0 finished.
        Expected: an error naming rank 1.
        """
        self.write_rank(0, 2, [0])
        with self.assertRaisesRegex(FileNotFoundError, "Rank 1 of 2"):
            self.read(2, 1)

    def test_files_of_another_format_or_with_lost_rows_are_refused(self) -> None:
        """
        Input: a marker of an older format version, and a marker that counts more rows than the
            file holds.
        Expected: an error for both.
        """
        self.write_rank(0, 1, [0])
        path = self.directory / "rank_0.json"
        marker = json.loads(path.read_text())
        path.write_text(json.dumps({**marker, "format_version": 0}))
        with self.assertRaisesRegex(ValueError, "expected"):
            self.read(1, 1)
        path.write_text(json.dumps({**marker, "num_rows": {**marker["num_rows"], "frames": 9}}))
        with self.assertRaisesRegex(ValueError, "holds 1 rows, rank wrote 9"):
            self.read(1, 1)

    def test_repeated_evaluation_replaces_the_files(self) -> None:
        """
        Input: an evaluation of two ranks, repeated by one rank in the same folder.
        Expected: the files of the first attempt are gone, those of the missing rank included.
        """
        self.write_rank(0, 2, [0])
        self.write_rank(1, 2, [1])
        self.write_rank(0, 1, [0, 1])
        self.assertEqual(self.read(1, 2).num_scored_frames(), 2)
        self.assertEqual(
            sorted(path.name for path in self.directory.iterdir()),
            ["detection_matches_val_rank_0.parquet", "frames_val_rank_0.parquet", "rank_0.json"],
        )


class TestRetention(ResultFilesTestCase):
    """Which validation folders are deleted."""

    def test_best_and_latest_validations_are_kept(self) -> None:
        """
        Input: validations at steps 10 to 40 of which step 20 was the best, a sanity check, a test
            folder and a file of the user.
        Expected: steps 20 and 40, the test folder and the file stay.
        """
        root = self.directory.parent
        for name in ("sanity_step_0", "test_step_0", "notes_step_1"):
            (root / name).mkdir()
        for step in (10, 20, 30, 40):
            folder = root / f"val_step_{step}"
            folder.mkdir()
            prune_validation_folders(root, folder, ["val/mAP"] if step == 20 else [])
        self.assertEqual(
            sorted(path.name for path in root.iterdir()),
            ["best.json", "notes_step_1", "test_step_0", "val_step_20", "val_step_40"],
        )


class TestEvaluationConfig(unittest.TestCase):
    """The ``evaluation`` config node."""

    def test_timeout_is_configurable(self) -> None:
        """
        Input: a timeout of 90 minutes, and timeouts of zero and of a misspelled key.
        Expected: the process group gets 90 minutes, the others are refused.
        """
        self.assertEqual(EvaluationConfig(sync_timeout_minutes=90).sync_timeout.seconds, 5400)
        for arguments in ({"sync_timeout_minutes": 0}, {"timeout": 90}):
            with self.assertRaises(ValidationError):
                EvaluationConfig(**arguments)


if __name__ == "__main__":
    unittest.main()
