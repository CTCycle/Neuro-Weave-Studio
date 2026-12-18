# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from common.path import (
    CACHE_ROOT,
    REPOSITORY_ROOT,
    RUNTIME_DISCOVERY_CACHE_PATH,
    RUNTIME_EXPORT_ROOT,
    RUNTIME_LOG_ROOT,
    RUNTIME_ROOT,
)
from domain.enums import ExecutionBackend
from domain.runtime import WorkerConfiguration

_IDENTITY_FIELDS = frozenset({"app_name", "app_version"})
_PATH_FIELDS = (
    "log_file",
    "export_root",
    "ml_job_root",
    "tensor_inspection_root",
    "runtime_discovery_path",
)


###############################################################################
def _empty_runtime_preferences() -> dict[ExecutionBackend, WorkerConfiguration]:
    return {}


###############################################################################
class Settings(BaseModel):
    """Validated application settings persisted by the selected database."""

    model_config = ConfigDict(extra="forbid")

    app_name: str = "NeuroWeave Studio"
    app_version: str = "1.0.2"
    log_level: str = Field(default="INFO", pattern=r"^(?i:DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    log_file: Path = RUNTIME_LOG_ROOT / "backend.log"
    export_root: Path = RUNTIME_EXPORT_ROOT
    ml_job_root: Path = RUNTIME_ROOT / "ml-jobs"
    tensor_inspection_root: Path = RUNTIME_ROOT / "tensor-inspections"
    tensor_inspection_ttl_seconds: int = Field(default=600, ge=60, le=86_400)
    ml_worker_timeout_seconds: int = Field(default=300, ge=1, le=86_400)
    runtime_discovery_timeout_seconds: int = Field(default=60, ge=1, le=600)
    ml_cancel_grace_seconds: int = Field(default=5, ge=1, le=300)
    ml_terminate_grace_seconds: int = Field(default=5, ge=1, le=300)
    ml_job_history_limit: int = Field(default=100, ge=10, le=1_000)
    runtime_discovery_path: Path = RUNTIME_DISCOVERY_CACHE_PATH
    runtime_preferences: dict[ExecutionBackend, WorkerConfiguration] = Field(
        default_factory=_empty_runtime_preferences
    )
    runtime_preference_backend: ExecutionBackend | None = None

    # -------------------------------------------------------------------------
    @model_validator(mode="after")
    def validate_runtime_preferences(self) -> Settings:
        for backend, preference in self.runtime_preferences.items():
            if preference.backend != backend:
                raise ValueError("Each runtime preference must match its backend key")
        if (
            self.runtime_preference_backend is not None
            and self.runtime_preference_backend not in self.runtime_preferences
        ):
            raise ValueError("The selected runtime backend must have a saved preference")
        return self

    # -------------------------------------------------------------------------
    @field_validator(*_PATH_FIELDS, mode="before")
    @classmethod
    def resolve_relative_paths(cls, value: object) -> object:
        if value is None:
            return value
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else (REPOSITORY_ROOT / path).resolve()

    # -------------------------------------------------------------------------
    @field_validator("runtime_discovery_path")
    @classmethod
    def validate_runtime_discovery_cache_path(cls, value: Path) -> Path:
        path = value.resolve()
        try:
            path.relative_to(CACHE_ROOT.resolve())
        except ValueError as error:
            raise ValueError(
                f"runtime_discovery_path must be beneath the canonical cache root {CACHE_ROOT}"
            ) from error
        return path


###############################################################################
def adopt_stored_settings(payload: dict[str, Any]) -> dict[str, Any]:
    """Refresh stored values that describe the installation, not a user choice.

    The application identity always comes from the running code. When the
    database was last used from another installation folder, paths beneath that
    folder are moved to this one; paths elsewhere are kept as chosen.
    """

    adopted = {key: value for key, value in payload.items() if key not in _IDENTITY_FIELDS}
    discovery_path = Path(
        str(adopted.get("runtime_discovery_path") or RUNTIME_DISCOVERY_CACHE_PATH)
    )
    previous_root = next(
        (
            parent.parent.parent
            for parent in discovery_path.parents
            if (parent.parent.name, parent.name) == (CACHE_ROOT.parent.name, CACHE_ROOT.name)
        ),
        REPOSITORY_ROOT,
    )
    if previous_root != REPOSITORY_ROOT:
        for name in _PATH_FIELDS:
            path = Path(str(adopted.get(name) or ""))
            if path.is_relative_to(previous_root):
                adopted[name] = str(REPOSITORY_ROOT / path.relative_to(previous_root))
    return adopted


###############################################################################
class DatabaseSettings(BaseModel):
    """Validated SQLite connection parameters shared by repositories."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sqlite_path: Path
    connect_timeout: int = Field(default=30, ge=1, le=300)


###############################################################################
def get_settings() -> Settings:
    """Return code defaults; runtime values are loaded from the active database."""

    return Settings()


###############################################################################
