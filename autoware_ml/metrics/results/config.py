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

"""Settings of the result files an evaluation writes and of the wait between the ranks."""

from __future__ import annotations

from datetime import timedelta
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from autoware_ml.metrics.base import EvalStage


class ValidationFileRetention(str, Enum):
    """Which validation folders stay on disk after a validation."""

    BEST_AND_LATEST = "best_and_latest"
    ALL = "all"


class EvaluationConfig(BaseModel):
    """
    How the ranks of an evaluation exchange their results, the ``evaluation`` config node.

    Attributes:
      sync_timeout_minutes: Longest time a rank waits for the others, first until every rank has
        written its files and then until rank 0 has computed the metrics. The evaluation has a
        process group of its own for it, the timeout of the training collectives stays as it is.
      keep_validation_files: Validation folders kept on disk. ``best_and_latest`` keeps the latest
        validation and the ones the checkpoints selected by a validation metric come from, ``all``
        deletes none. The files of a test run are never deleted.
      box_table_stages: Stages at which every predicted and every ground truth box is written as
        well, and every match of a tracking suite. No metric reads these tables, they are for
        analysis.
      point_table_scenes: Scenes of which every evaluated point is written as well, at the
        ``box_table_stages``, named by the scene identifier the dataset gives. The points of a
        whole split would take far more space than every other table, so none are written by
        default. No metric reads the table.
      num_eval_workers: Processes every rank matches its boxes and streams in at the end of the
        epoch and counts its points for the point metrics in during the epoch, 0 to do so in the
        process of the rank. It changes no metric and no file.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sync_timeout_minutes: float = Field(default=60.0, gt=0.0, allow_inf_nan=False)
    keep_validation_files: ValidationFileRetention = ValidationFileRetention.BEST_AND_LATEST
    box_table_stages: tuple[EvalStage, ...] = (EvalStage.TEST,)
    point_table_scenes: tuple[str, ...] = ()
    num_eval_workers: int = Field(default=0, ge=0)

    @property
    def sync_timeout(self) -> timedelta:
        """The timeout as the process group takes it."""
        return timedelta(minutes=self.sync_timeout_minutes)
