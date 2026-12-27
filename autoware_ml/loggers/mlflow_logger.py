# Copyright 2025 TIER IV, Inc.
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

"""Experiment logger backed by a local MLflow store or an MLflow server."""

import json
import logging
import re
import time
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from lightning.fabric.utilities.logger import _convert_params, _flatten_dict
from lightning.pytorch.loggers import MLFlowLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from mlflow.entities import Param, RunTag
from mlflow.exceptions import MlflowException
from mlflow.system_metrics.system_metrics_monitor import SystemMetricsMonitor
from mlflow.tracking import MlflowClient

from autoware_ml.loggers.experiment_logger import ExperimentLogger
from autoware_ml.loggers.run import RunContext, RunSpec, build_run_tags

MLFLOW_PARENT_RUN_ID = "mlflow.parentRunId"
MLFLOW_RUN_NAME = "mlflow.runName"
MLFLOW_SYSTEM_TAG_PREFIX = "mlflow."
MLFLOW_PARAM_KEY_REPLACEMENTS = (
    ("&", "and"),
    ("(", ""),
    (")", ""),
)
MLFLOW_PARAM_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_.\- /:]+$")
# Mirrors the value truncation MLFlowLogger.log_hyperparams applies before logging.
MLFLOW_PARAM_VALUE_LIMIT = 250
MLFLOW_TAG_VALUE_LIMIT = 5000
# Limits of one MLflow log_batch call for the config of a run without a trainer.
MLFLOW_PARAM_BATCH_SIZE = 100
MLFLOW_CONFIG_PARAM_VALUE_LIMIT = 6000
PARAM_DRIFT_TAG = "param_drift"
SQLITE_URI_PREFIX = "sqlite:///"
SERVER_URI_SCHEMES = ("http", "https")
# HTTP status equivalents of the MLflow errors of a store that cannot be reached for now. A locked
# database is a 503, a refused or timed out connection a 500.
UNAVAILABLE_STORE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
# Attempts to write one set of metrics to a SQLite store. MLflow waits up to 20 s for the lock in
# each. The HTTP client of MLflow retries by itself, so a server gets one attempt.
SQLITE_METRIC_ATTEMPTS = 3
SQLITE_METRIC_RETRY_DELAY_S = 5.0

logger = logging.getLogger(__name__)


class SkippingMLFlowLogger(MLFlowLogger):
    """Lightning ``MLFlowLogger`` that skips metrics while the store is unavailable.

    The trainer logs the metrics inside the training loop, so an error would end the training.
    Losing points of a curve is cheaper than losing the job. Every other error still raises.
    """

    @rank_zero_only
    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Log metrics, or skip them with a warning when the store stays unavailable.

        Args:
            metrics: Metric values by name.
            step: Step the metrics belong to.

        Raises:
            MlflowException: If the store refuses the metrics for another reason.
        """
        is_sqlite = self._tracking_uri.startswith(SQLITE_URI_PREFIX)
        attempts = SQLITE_METRIC_ATTEMPTS if is_sqlite else 1
        for attempt in range(1, attempts + 1):
            try:
                super().log_metrics(metrics, step)
                return
            except MlflowException as error:
                if error.get_http_status_code() not in UNAVAILABLE_STORE_STATUS_CODES:
                    raise
                if attempt == attempts:
                    logger.warning(
                        "Skipped the metrics %s of step %s, the MLflow store is unavailable: %s",
                        sorted(metrics),
                        step,
                        error,
                    )
                    return
            time.sleep(SQLITE_METRIC_RETRY_DELAY_S)


class MlflowExperimentLogger(ExperimentLogger[MLFlowLogger]):
    """Experiment logger backed by a local MLflow store or an MLflow server.

    The store is a SQLite database the process opens itself, or a server it reaches over HTTP.
    The runs of an experiment keep their files in
    ``<artifact_root>/<experiment_name>/<run_id>/artifacts``, the artifact directory MLflow
    assigns to the run, so the MLflow UI lists them as the run artifacts. The files are written
    directly to that directory with either store, never through the server. A run nests under the run it was made
    from, so a test or deploy run appears below its training run.
    """

    name = "mlflow"
    # artifact_location is set by the experiment, which create_run makes with its own root.
    run_arguments = frozenset(
        {"experiment_name", "run_name", "run_id", "tags", "artifact_location"}
    )
    reserved_tags = frozenset({PARAM_DRIFT_TAG})
    reserved_tag_prefixes = (MLFLOW_SYSTEM_TAG_PREFIX,)

    def __init__(
        self,
        tags: Mapping[str, Any],
        trainer_logger: Mapping[str, Any],
        artifact_root: str | None = None,
    ) -> None:
        """Initialize the logger.

        Args:
            tags: Tags of the config, added to every run the logger creates.
            trainer_logger: Arguments of the Lightning ``MLFlowLogger``. Its ``tracking_uri`` is
                the ``sqlite:///`` URI of a database, a relative path resolves against the current
                working directory, or the ``http(s)://`` address of an MLflow server.
            artifact_root: Directory that holds the files of all experiments. ``None`` uses the
                directory of the SQLite database. A server needs it set, to a directory every
                machine that runs a stage sees at the same path.

        Raises:
            ValueError: If ``trainer_logger`` has no or an unsupported ``tracking_uri`` or sets an
                argument the logger sets for every run, ``tags`` sets a tag Autoware-ML or MLflow
                sets on the runs, or ``artifact_root`` is missing for a server.
        """
        super().__init__(tags, trainer_logger)
        if "tracking_uri" not in self.trainer_logger_arguments:
            raise ValueError("logger.trainer_logger must set the tracking_uri of the MLflow store.")
        self.tracking_uri = resolve_tracking_uri(self.trainer_logger_arguments["tracking_uri"])
        self.artifact_root = resolve_artifact_root(artifact_root, self.tracking_uri)

    def create_run(self, spec: RunSpec) -> RunContext:
        """Create a new MLflow run and its artifact directory.

        Args:
            spec: The run to create.

        Returns:
            The created run.
        """
        client = MlflowClient(tracking_uri=self.tracking_uri)
        experiment_id = ensure_experiment(
            client,
            spec.experiment_name,
            generate_artifact_location(spec.experiment_name, self.artifact_root),
        )
        mlflow_run = client.create_run(
            experiment_id=experiment_id,
            tags={MLFLOW_RUN_NAME: spec.run_name},
            run_name=spec.run_name,
        )
        artifact_dir = artifact_uri_to_path(mlflow_run.info.artifact_uri)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        hydra_dir = artifact_dir / "hydra" if spec.hydra_dir is None else spec.hydra_dir
        tags = {
            **build_run_tags(
                spec.config_name, hydra_dir, spec.stage, artifact_dir, spec.extra_tags
            ),
            **self.tags,
        }
        lineage_tags = (
            {} if spec.parent_run_id is None else {MLFLOW_PARENT_RUN_ID: spec.parent_run_id}
        )
        client.log_batch(
            mlflow_run.info.run_id,
            tags=[RunTag(key, value) for key, value in {**tags, **lineage_tags}.items()],
        )
        return RunContext(
            logger=self.name,
            experiment_name=spec.experiment_name,
            run_id=mlflow_run.info.run_id,
            run_name=spec.run_name,
            tags=tags,
            artifact_dir=artifact_dir,
            hydra_dir=hydra_dir,
            reopened=False,
        )

    def load_run(self, experiment_name: str, run_id: str, reopened: bool) -> RunContext:
        """Load an MLflow run from the store.

        Args:
            experiment_name: Experiment the run must belong to.
            run_id: Id of the run.
            reopened: Whether the run continues an earlier invocation.

        Returns:
            The run.

        Raises:
            ValueError: If the run belongs to another experiment.
            RuntimeError: If the run has no ``hydra_dir`` tag.
        """
        client = MlflowClient(tracking_uri=self.tracking_uri)
        mlflow_run = client.get_run(run_id)
        run_experiment_name = client.get_experiment(mlflow_run.info.experiment_id).name
        if run_experiment_name != experiment_name:
            raise ValueError(
                f"MLflow run '{run_id}' belongs to experiment '{run_experiment_name}', "
                f"not to '{experiment_name}'."
            )
        if "hydra_dir" not in mlflow_run.data.tags:
            raise RuntimeError(f"MLflow run '{run_id}' is missing the required 'hydra_dir' tag.")
        return RunContext(
            logger=self.name,
            experiment_name=experiment_name,
            run_id=run_id,
            run_name=mlflow_run.info.run_name,
            tags={
                key: value
                for key, value in mlflow_run.data.tags.items()
                if not key.startswith(MLFLOW_SYSTEM_TAG_PREFIX)
            },
            artifact_dir=artifact_uri_to_path(mlflow_run.info.artifact_uri),
            hydra_dir=Path(mlflow_run.data.tags["hydra_dir"]),
            reopened=reopened,
        )

    def reopen_run(self, experiment_name: str, run_id: str) -> RunContext:
        """Load an MLflow run and set its status back to RUNNING.

        Args:
            experiment_name: Experiment the run must belong to.
            run_id: Id of the run.

        Returns:
            The run, marked as reopened.
        """
        run = self.load_run(experiment_name, run_id, reopened=True)
        MlflowClient(tracking_uri=self.tracking_uri).update_run(run_id, status="RUNNING")
        return run

    def build_trainer_logger(self, run: RunContext) -> MLFlowLogger:
        """Build the Lightning ``MLFlowLogger`` bound to an existing run.

        Args:
            run: The run.

        Returns:
            The logger. It never creates a run of its own, and it skips metrics while the store is
            unavailable.
        """
        return SkippingMLFlowLogger(
            **{**self.trainer_logger_arguments, "tracking_uri": self.tracking_uri},
            experiment_name=run.experiment_name,
            run_name=run.run_name,
            run_id=run.run_id,
        )

    def log_hyperparameters(self, trainer_logger: MLFlowLogger, params: dict[str, Any]) -> None:
        """Log the resolved config as MLflow parameters.

        MLflow parameters are immutable, so a reopened run only logs the keys it has not logged
        yet. A changed value keeps the value logged first and is warned about and recorded in
        the ``param_drift`` tag of the run. The values in effect are always the config's.

        Args:
            trainer_logger: MLflow logger bound to the run.
            params: Resolved config.
        """
        sanitized = sanitize_mlflow_param_keys(params)
        # Off rank zero the MLflow experiment is a dummy and log_hyperparams is a
        # no-op, so the reconciliation must not (and cannot) run there.
        if rank_zero_only.rank == 0:
            sanitized = _drop_params_already_logged(trainer_logger, sanitized)
        trainer_logger.log_hyperparams(sanitized)

    @contextmanager
    def monitor_system_metrics(self, run: RunContext) -> Iterator[None]:
        """Record the system metrics of the machine of rank zero into the run.

        Args:
            run: The run.

        Yields:
            Nothing, the metrics are recorded while the context is entered.
        """
        with ExitStack() as stack:
            if rank_zero_only.rank == 0:
                monitor = SystemMetricsMonitor(run.run_id, tracking_uri=self.tracking_uri)
                monitor.start()
                stack.callback(monitor.finish)
            yield

    def log_config(self, trainer_logger: MLFlowLogger, params: dict[str, Any]) -> None:
        """Log the resolved config as MLflow parameters with dotted keys.

        Args:
            trainer_logger: MLflow logger bound to the run.
            params: Resolved config.
        """
        flattened = _flatten_params("", sanitize_mlflow_param_keys(params))
        items = list(flattened.items())
        client = MlflowClient(tracking_uri=self.tracking_uri)
        for start in range(0, len(items), MLFLOW_PARAM_BATCH_SIZE):
            batch = [
                Param(key=key, value=value[:MLFLOW_CONFIG_PARAM_VALUE_LIMIT])
                for key, value in items[start : start + MLFLOW_PARAM_BATCH_SIZE]
            ]
            client.log_batch(trainer_logger.run_id, params=batch)

    def end_run(self, run: RunContext, succeeded: bool) -> None:
        """Set the status of the run to FINISHED or FAILED.

        Only rank zero sets it, as only rank zero logs the hyperparameters and the system
        metrics, so the ranks of a distributed run do not race on one status.

        Args:
            run: The run.
            succeeded: Whether the stage or the command of the run finished without raising.
        """
        if rank_zero_only.rank != 0:
            return
        MlflowClient(tracking_uri=self.tracking_uri).set_terminated(
            run.run_id, status="FINISHED" if succeeded else "FAILED"
        )


def _drop_params_already_logged(trainer_logger: MLFlowLogger, params: dict) -> dict:
    """Keep MLflow params append-only when attaching to an existing run.

    Args:
        trainer_logger: MLflow logger attached to the current run.
        params: Sanitized configuration parameters about to be logged.

    Returns:
        Flattened parameters that are not yet logged on the run.
    """
    logged = trainer_logger.experiment.get_run(trainer_logger.run_id).data.params
    if not logged:
        return params

    flattened = _flatten_dict(_convert_params(params))
    new_params: dict[str, object] = {}
    drifted: list[str] = []
    for key, value in flattened.items():
        if key not in logged:
            new_params[key] = value
        elif logged[key] != str(value)[:MLFLOW_PARAM_VALUE_LIMIT]:
            drifted.append(f"{key}: {logged[key]} -> {value}")
    for entry in drifted:
        logger.warning("Param drift against the run's logged params: %s", entry)
    if drifted:
        trainer_logger.experiment.set_tag(
            trainer_logger.run_id, PARAM_DRIFT_TAG, "; ".join(drifted)[:MLFLOW_TAG_VALUE_LIMIT]
        )
    return new_params


def _flatten_params(prefix: str, value: Any) -> dict[str, str]:
    """Flatten nested config values into MLflow parameter strings.

    Args:
        prefix: Current flattened key prefix.
        value: Nested value to flatten.

    Returns:
        Flat mapping from dotted keys to string values, lists as JSON.
    """
    if isinstance(value, dict):
        result: dict[str, str] = {}
        for key, nested_value in value.items():
            nested_prefix = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten_params(nested_prefix, nested_value))
        return result
    if isinstance(value, list):
        return {prefix: json.dumps(value)}
    return {prefix: str(value)}


def sanitize_mlflow_param_key(key: str) -> str:
    """Return a key accepted by MLflow parameter logging.

    Args:
        key: Original config key.

    Returns:
        Sanitized MLflow parameter key.
    """
    sanitized_key = key
    for source, target in MLFLOW_PARAM_KEY_REPLACEMENTS:
        sanitized_key = sanitized_key.replace(source, target)
    if MLFLOW_PARAM_KEY_PATTERN.fullmatch(sanitized_key) is None:
        raise ValueError(
            f"Invalid MLflow parameter key after sanitization: {sanitized_key} (original: {key})"
        )
    return sanitized_key


def sanitize_mlflow_param_keys(value: Any) -> Any:
    """Sanitize mapping keys before sending parameters to MLflow.

    Args:
        value: Resolved configuration value.

    Returns:
        Configuration value with MLflow-compatible mapping keys.
    """
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, nested_value in value.items():
            sanitized_key = sanitize_mlflow_param_key(str(key))
            if sanitized_key in sanitized:
                raise ValueError(
                    f"MLflow parameter key collision after sanitization: {sanitized_key}"
                )
            sanitized[sanitized_key] = sanitize_mlflow_param_keys(nested_value)
        return sanitized
    if isinstance(value, list):
        return [sanitize_mlflow_param_keys(item) for item in value]
    return value


def resolve_tracking_uri(tracking_uri: str) -> str:
    """Resolve the tracking URI of the config.

    Args:
        tracking_uri: ``sqlite:///`` path of a database or ``http(s)://`` address of an MLflow
            server.

    Returns:
        The URI, a relative SQLite path made absolute against the current working directory.

    Raises:
        ValueError: If the URI has another scheme or an HTTP address has no host.
    """
    if tracking_uri.startswith(SQLITE_URI_PREFIX):
        db_path = Path(tracking_uri.removeprefix(SQLITE_URI_PREFIX))
        return f"{SQLITE_URI_PREFIX}{db_path.resolve()}"
    parsed = urlparse(tracking_uri)
    if parsed.scheme in SERVER_URI_SCHEMES and parsed.hostname:
        return tracking_uri
    raise ValueError(
        f"Unsupported MLflow tracking URI '{tracking_uri}'. Use sqlite:///<path> for a local "
        "database or http(s)://<host>:<port> for an MLflow server."
    )


def resolve_artifact_root(artifact_root: str | None, tracking_uri: str) -> Path:
    """Resolve the directory that holds the files of all experiments.

    Args:
        artifact_root: Directory from the config, or ``None`` for the directory of the SQLite
            database.
        tracking_uri: Resolved tracking URI.

    Returns:
        Absolute path of the directory.

    Raises:
        ValueError: If no directory is given for an MLflow server, whose address does not tell
            where the files go.
    """
    if artifact_root is not None:
        return Path(artifact_root).resolve()
    if not tracking_uri.startswith(SQLITE_URI_PREFIX):
        raise ValueError(
            f"logger.artifact_root must be set for the MLflow server '{tracking_uri}', the runs "
            "write their files directly to that directory."
        )
    return Path(tracking_uri.removeprefix(SQLITE_URI_PREFIX)).parent


def generate_artifact_location(experiment_name: str, artifact_root: Path) -> str:
    """Return the artifact root URI of an experiment.

    Args:
        experiment_name: Experiment name from
            :func:`~autoware_ml.loggers.run.generate_experiment_name`.
        artifact_root: Directory that holds the files of all experiments.

    Returns:
        ``<artifact_root>/<experiment_name>`` as a file URI. The root is keyed on the experiment
        name, the same key as the experiment itself, so an experiment never meets a second root.
    """
    return (artifact_root / experiment_name).resolve().as_uri()


def artifact_uri_to_path(artifact_uri: str) -> Path:
    """Convert a local MLflow artifact URI into a filesystem path."""
    parsed = urlparse(artifact_uri)
    if parsed.scheme in {"", "file"}:
        raw_path = unquote(parsed.path) if parsed.scheme == "file" else artifact_uri
        return Path(raw_path).resolve()
    raise ValueError(
        f"Unsupported MLflow artifact URI '{artifact_uri}'. "
        "Autoware-ML requires local filesystem-backed MLflow artifacts."
    )


def ensure_experiment(
    client: MlflowClient,
    experiment_name: str,
    artifact_location: str,
) -> str:
    """Resolve an experiment and require the semantic artifact root."""
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return client.create_experiment(
            experiment_name,
            artifact_location=artifact_location,
        )

    current_location = artifact_uri_to_path(experiment.artifact_location)
    target_location = artifact_uri_to_path(artifact_location)
    if current_location != target_location:
        raise RuntimeError(
            f"Experiment '{experiment_name}' already exists with artifact root "
            f"'{current_location}', expected '{target_location}'. "
            "Set logger.artifact_root to the root the MLflow store was created with, or use another "
            "store."
        )
    return experiment.experiment_id
