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

"""Unit tests for the checkpoint written before validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.demos.boring_classes import BoringModel

from autoware_ml.callbacks.pre_validation_checkpoint import PreValidationCheckpoint

_FAILURE = "metrics failed"


class _Model(BoringModel):
    """Logs its epochs, and fails in the metrics of ``failing_epoch``."""

    def __init__(self, failing_epoch: int | None = None) -> None:
        super().__init__()
        self.failing_epoch = failing_epoch
        self.trained_epochs: list[int] = []

    def on_train_epoch_start(self) -> None:
        self.trained_epochs.append(self.current_epoch)

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking:
            return
        if self.current_epoch == self.failing_epoch:
            raise RuntimeError(_FAILURE)
        self.log("val/score", float(self.current_epoch))


class TestPreValidationCheckpoint(unittest.TestCase):
    """What ``last.ckpt`` holds after a validation that failed or succeeded."""

    def setUp(self) -> None:
        """Create the checkpoint directory."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.last = self.directory / "last.ckpt"

    def make_trainer(self, **kwargs: object) -> Trainer:
        """A three epoch CPU trainer with the default checkpoint callbacks."""
        return Trainer(
            max_epochs=3,
            limit_train_batches=2,
            limit_val_batches=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=self.directory,
            callbacks=[
                ModelCheckpoint(
                    dirpath=self.directory,
                    filename="best",
                    monitor="val/score",
                    mode="max",
                    save_on_train_epoch_end=False,
                ),
                ModelCheckpoint(
                    dirpath=self.directory,
                    filename="last",
                    enable_version_counter=False,
                    save_on_train_epoch_end=False,
                ),
                PreValidationCheckpoint(str(self.directory)),
            ],
            **kwargs,
        )

    def load_last(self) -> dict:
        """Content of ``last.ckpt``."""
        return torch.load(self.last, weights_only=False)

    def test_failing_validation_keeps_the_epoch(self) -> None:
        """
        Input: a run whose metrics raise in the validation of epoch 1, and a resume from its
            ``last.ckpt``.
        Expected: ``last.ckpt`` holds the two optimizer steps of both epochs, and the resumed run
            trains epoch 2 only.
        """
        with self.assertRaisesRegex(RuntimeError, _FAILURE):
            self.make_trainer().fit(_Model(failing_epoch=1))
        self.assertEqual(self.load_last()["global_step"], 4)

        resumed = _Model()
        self.make_trainer().fit(resumed, ckpt_path=self.last)
        self.assertEqual(resumed.trained_epochs, [2])

    def test_finished_validation_replaces_the_checkpoint(self) -> None:
        """
        Input: a run whose three validations succeed, the best score in the last one.
        Expected: ``last.ckpt`` holds the best score of the last validation, so a resume does not
            replace ``best.ckpt`` by a worse epoch.
        """
        self.make_trainer().fit(_Model())
        scores = [
            float(state["best_model_score"])
            for state in self.load_last()["callbacks"].values()
            if state.get("monitor") == "val/score"
        ]
        self.assertEqual(scores, [2.0])

    def test_nothing_is_written_outside_training(self) -> None:
        """
        Input: a ``validate`` call, and a ``fit`` with ``fast_dev_run``.
        Expected: no checkpoint is written by either.
        """
        self.make_trainer().validate(_Model())
        self.make_trainer(fast_dev_run=True).fit(_Model())
        self.assertFalse(self.last.exists())


if __name__ == "__main__":
    unittest.main()
