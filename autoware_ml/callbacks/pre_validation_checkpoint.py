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

"""Checkpoint written before validation, so a failing validation does not cost the epoch."""

from __future__ import annotations

from pathlib import Path

import lightning as L
from lightning.pytorch.trainer.states import TrainerFn


class PreValidationCheckpoint(L.Callback):
    """Save the full training state when a validation inside training starts.

    The checkpoint callbacks that read a validation metric save after the validation. Without
    this callback a validation that fails, hangs or runs into the time limit loses the epoch
    trained before it. The file is overwritten at every validation. Point a ``ModelCheckpoint``
    that saves after validation at the same file, and it holds the callback states of the
    finished validation, such as the best score, whenever the validation succeeds.

    A run resumed from the checkpoint written here continues with the next training epoch and
    does not repeat the interrupted validation.
    """

    def __init__(self, dirpath: str, filename: str = "last") -> None:
        """Store where the checkpoint is written.

        Args:
            dirpath: Directory of the checkpoint.
            filename: Name of the checkpoint without its ``.ckpt`` extension.
        """
        super().__init__()
        self.filepath = Path(dirpath) / f"{filename}.ckpt"

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Save the checkpoint, except in a sanity check, a dev run or a run that only validates.

        Args:
            trainer: The running trainer.
            pl_module: The trained module.
        """
        is_fitting = trainer.state.fn == TrainerFn.FITTING
        if not is_fitting or trainer.sanity_checking or trainer.fast_dev_run:
            return
        trainer.save_checkpoint(self.filepath)
