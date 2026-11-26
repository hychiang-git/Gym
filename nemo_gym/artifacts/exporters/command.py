# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Opt-in commands that process finished runs in an isolated exporter environment."""

import json
import logging
import re
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

from omegaconf import DictConfig, ListConfig, OmegaConf
from pydantic import ConfigDict, Field, JsonValue, field_validator

from nemo_gym.artifacts.exporters.base import (
    ExportResult,
    ExportState,
    _artifact_version,
    _valid_export_receipt,
    unexportable_reason,
)
from nemo_gym.artifacts.exporters.isolated import ExportPreparationError, IsolatedExporter
from nemo_gym.artifacts.run_artifacts import RunArtifacts
from nemo_gym.config.config_types import RunExportConfig


logger = logging.getLogger(__name__)
COMMAND_EXPORT_RETRY_HINT = (
    "Correct the command exporter settings and rerun `gym eval export command` on the existing rollouts to "
    "backfill; the evaluation does not need to run again."
)
_ARTIFACT_PATHS = (
    "rollouts_jsonl_fpath",
    "resolved_config_yaml_fpath",
    "aggregate_metrics_json_fpath",
    "failures_jsonl_fpath",
    "materialized_inputs_jsonl_fpath",
)


class CommandExportConfig(RunExportConfig):
    """Settings for `gym eval export command`; credentials belong in the worker's environment."""

    model_config = ConfigDict(hide_input_in_errors=True)

    argv: list[str] = Field(min_length=1, description="Executable and arguments, run directly without a shell.")
    requirements: list[str] = Field(default_factory=list, description="pip requirements for the isolated command.")
    input: dict[str, JsonValue] = Field(default_factory=dict, description="Caller data included in JSON stdin.")
    timeout_s: float = Field(default=300, gt=0, allow_inf_nan=False, description="Command deadline in seconds.")
    required_exports: list[str] = Field(
        default_factory=list, description="Exporters whose current version-1 delivery receipts must exist first."
    )

    @field_validator("argv", "requirements", "input", "required_exports", mode="before")
    @classmethod
    def plain_containers(cls, value: object) -> object:
        """Accept the same Hydra containers as other exporter configurations."""
        return OmegaConf.to_container(value, resolve=True) if isinstance(value, (DictConfig, ListConfig)) else value

    @field_validator("argv")
    @classmethod
    def executable_and_arguments(cls, value: list[str]) -> list[str]:
        """Keep argv literal, including empty arguments, while requiring a usable executable."""
        if not value[0].strip() or any("\0" in item for item in value):
            raise ValueError("argv needs a nonempty executable and must not contain NUL characters")
        return value

    @field_validator("requirements")
    @classmethod
    def nonempty_requirements(cls, value: list[str]) -> list[str]:
        if any(not item.strip() or "\0" in item for item in value):
            raise ValueError("requirements must be nonempty package specifiers")
        return value

    @field_validator("input")
    @classmethod
    def finite_json(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        json.dumps(value, allow_nan=False)
        return value

    @field_validator("required_exports")
    @classmethod
    def receipt_names(cls, value: list[str]) -> list[str]:
        if any(name == "command" or not re.fullmatch(r"[a-z][a-z0-9_-]*", name) for name in value):
            raise ValueError("required_exports must name other exporters without path separators")
        return value


class CommandExporter(IsolatedExporter):
    """Run a configured command after a finished run; installation alone never enables it.

    The command receives a versioned JSON request on stdin and returns a JSON export outcome on stdout.
    Its worker owns the deadline so it can terminate the command's process group before reporting failure.
    """

    name: ClassVar[str] = "command"
    config_model: ClassVar[type[RunExportConfig]] = CommandExportConfig
    worker_fpath: ClassVar[Path] = Path(__file__).with_name("_command_worker.py")
    config: CommandExportConfig

    def required_packages(self) -> tuple[str, ...]:
        return tuple(self.config.requirements)

    def build_payload(self, artifacts: RunArtifacts, workdir: Path) -> dict[str, JsonValue]:
        """Pass durable absolute paths, never files staged in the temporary worker directory."""
        try:
            reason = unexportable_reason(artifacts, rollouts_required=False)
            if reason is not None:
                raise ExportPreparationError(reason)
            receipts: dict[str, JsonValue] = {}
            if self.config.required_exports:
                version = _artifact_version(artifacts)
                for name in self.config.required_exports:
                    path = artifacts.export_done_fpath(name).absolute()
                    receipt = json.loads(path.read_bytes())
                    if not _valid_export_receipt(receipt, version) or receipt["artifacts"] != version:
                        raise ExportPreparationError(f"Export {name!r} has no current verified delivery receipt.")
                    receipts[name] = {"path": str(path), "receipt": receipt}
            return {
                "argv": self.config.argv,
                "timeout_s": self.config.timeout_s,
                "request": {
                    "schema_version": 1,
                    "artifacts": {name: str(getattr(artifacts, name).absolute()) for name in _ARTIFACT_PATHS},
                    "export_receipts": receipts,
                    "input": self.config.input,
                },
            }
        except (OSError, ValueError, RuntimeError) as exc:
            raise ExportPreparationError(f"Could not prepare command export: {exc}") from exc

    def export(self, artifacts: RunArtifacts) -> ExportResult:
        """Keep an optional command failure separate from the evaluation and explain export-only recovery."""
        try:
            result = super().export(artifacts)
        except Exception as exc:
            # This is the boundary to user-configured code, not an evaluation failure.
            result = ExportResult.failed(f"Could not run command exporter ({type(exc).__name__}).")
        if result.state is ExportState.FAILED:
            result = replace(result, error=f"{result.error} {COMMAND_EXPORT_RETRY_HINT}")
            logger.warning("%s", result.error)
        return result
