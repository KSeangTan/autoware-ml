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

"""Deletes the files of validations nobody needs any more."""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

_BEST_FILE = "best.json"
# The folders of a test run do not match, so they are never deleted
_VALIDATION_FOLDER = re.compile(r"(val|sanity)_step_\d+")


def prune_validation_folders(root: Path, latest: Path, selected_by: Sequence[str]) -> None:
    """Delete the validation folders except the latest one and the ones behind a best checkpoint.

    The folder of every best checkpoint is noted in ``best.json``, so a resumed run keeps it too.

    Args:
        root: Folder holding one folder per evaluation of the run.
        latest: Folder of the validation that just finished.
        selected_by: Checkpoint callbacks that saved this validation as their best one.
    """
    best_file = root / _BEST_FILE
    best: dict[str, str] = json.loads(best_file.read_text()) if best_file.exists() else {}
    if selected_by:
        best.update(dict.fromkeys(selected_by, latest.name))
        temporary_file = best_file.with_name(f".{_BEST_FILE}.tmp")
        temporary_file.write_text(json.dumps(best, indent=2) + "\n")
        temporary_file.rename(best_file)
    kept = {latest.name, *best.values()}
    for folder in sorted(root.iterdir()):
        if (
            folder.is_dir()
            and _VALIDATION_FOLDER.fullmatch(folder.name)
            and folder.name not in kept
        ):
            logger.info("Deleting the validation files in %s.", folder)
            shutil.rmtree(folder)
