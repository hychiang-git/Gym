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
import hashlib
import json
import logging
import os
import shutil
import signal
import time
import venv
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError
from pytest import CaptureFixture, LogCaptureFixture, MonkeyPatch, TempPathFactory

import nemo_gym.artifacts.exporters.isolated as isolated
from nemo_gym.artifacts.exporters.base import ExportState
from nemo_gym.artifacts.exporters.command import CommandExportConfig, CommandExporter
from nemo_gym.artifacts.exporters.isolated import ExporterEnvironmentError
from nemo_gym.artifacts.run_artifacts import RunArtifacts


ARTIFACT_FIELDS = (
    "rollouts_jsonl_fpath",
    "resolved_config_yaml_fpath",
    "aggregate_metrics_json_fpath",
    "failures_jsonl_fpath",
    "materialized_inputs_jsonl_fpath",
)


@pytest.fixture(scope="session")
def command_python(tmp_path_factory: TempPathFactory) -> Path:
    """Exercise the real worker in a dependency-free environment without installing packages."""
    environment = tmp_path_factory.mktemp("command-exporter") / ".venv"
    venv.EnvBuilder(with_pip=False).create(environment)
    return environment / "bin" / "python"


@pytest.fixture
def isolated_command(command_python: Path, monkeypatch: MonkeyPatch) -> list[tuple[str, ...]]:
    requested: list[tuple[str, ...]] = []

    def ready(venv_root: Path, name: str, requirements: tuple[str, ...]) -> Path:
        assert name == "command"
        requested.append(requirements)
        return command_python

    monkeypatch.setattr(isolated, "ensure_exporter_environment", ready)
    return requested


@pytest.fixture
def artifacts(tmp_path: Path) -> RunArtifacts:
    run = RunArtifacts(tmp_path / "rollouts.jsonl")
    run.rollouts_jsonl_fpath.write_text('{"reward":1}\n')
    run.resolved_config_yaml_fpath.write_text("model: example\n")
    run.failures_jsonl_fpath.write_text("")
    run.materialized_inputs_jsonl_fpath.write_text('{"task":1}\n')
    run.aggregate_metrics_json_fpath.write_text("[]")
    stamp = run.rollouts_jsonl_fpath.stat().st_mtime + 1
    os.utime(run.aggregate_metrics_json_fpath, (stamp, stamp))
    return run


def _exporter(artifacts: RunArtifacts, tmp_path: Path, **settings: object) -> CommandExporter:
    config = CommandExportConfig.model_validate(
        {
            "rollouts_jsonl_fpath": artifacts.rollouts_jsonl_fpath,
            "argv": ["python", "-c", 'print(\'{"state":"succeeded"}\')'],
            **settings,
        }
    )
    return CommandExporter(config, venv_root=tmp_path / "environments")


def _receipt(artifacts: RunArtifacts) -> dict[str, object]:
    return {
        "version": 1,
        "run_id": "exact-backend-run-17",
        "uploaded_rollouts": True,
        "rollout_projection_version": 1,
        "artifacts": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
            for name in ARTIFACT_FIELDS
            for path in (getattr(artifacts, name),)
        },
    }


class TestCommandConfig:
    def test_hydra_containers_and_defaults(self) -> None:
        config = CommandExportConfig.model_validate(
            OmegaConf.create(
                {
                    "rollouts_jsonl_fpath": "r.jsonl",
                    "argv": ["example", ""],
                    "input": {"nested": {"values": [1, True, None]}},
                }
            )
        )

        assert config.argv == ["example", ""]
        assert config.input == {"nested": {"values": [1, True, None]}}
        assert (config.requirements, config.required_exports, config.timeout_s) == ([], [], 300)
        json.dumps(config.input, allow_nan=False)

    @pytest.mark.parametrize(
        "settings",
        [
            {"argv": []},
            {"argv": [""]},
            {"argv": [" \t"]},
            {"argv": ["python", "nul\0arg"]},
            {"requirements": [""]},
            {"requirements": ["package\0name"]},
            {"timeout_s": 0},
            {"timeout_s": -1},
            {"timeout_s": float("nan")},
            {"timeout_s": float("inf")},
            {"timeout_s": float("-inf")},
            {"input": []},
            {"input": {"bad": float("nan")}},
            {"required_exports": ["command"]},
            {"required_exports": ["../mlflow"]},
            {"required_exports": ["mlflow/run"]},
        ],
    )
    def test_invalid_settings_are_rejected(self, settings: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            CommandExportConfig.model_validate({"rollouts_jsonl_fpath": "r.jsonl", "argv": ["example"], **settings})


def test_real_command_receives_literal_arguments_run_paths_and_environment(
    artifacts: RunArtifacts,
    tmp_path: Path,
    isolated_command: list[tuple[str, ...]],
    command_python: Path,
    monkeypatch: MonkeyPatch,
    capfd: CaptureFixture[str],
) -> None:
    captured = tmp_path / "request.json"
    sentinel = tmp_path / "shell-expanded"
    script = tmp_path / "command with spaces.py"
    script.write_text(
        "import importlib.util, json, os, sys\n"
        "from pathlib import Path\n"
        "request = json.load(sys.stdin)\n"
        "Path(request['input']['capture']).write_text(json.dumps(request))\n"
        "print('command diagnostic', file=sys.stderr)\n"
        "print(json.dumps({'state': 'succeeded', 'detail': {\n"
        "  'args': sys.argv[1:], 'prefix': sys.prefix, 'cwd': os.getcwd(),\n"
        "  'has_credential': bool(os.environ.get('COMMAND_TEST_TOKEN')),\n"
        "  'pythonpath': os.environ.get('PYTHONPATH'),\n"
        "  'can_import_gym': importlib.util.find_spec('nemo_gym') is not None}}))\n"
    )
    arguments = ["", "$HOME", f"$(touch {sentinel})", "a; b", "two words"]
    monkeypatch.setenv("COMMAND_TEST_TOKEN", "test-only-credential")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    before = _receipt(artifacts)
    exporter = _exporter(
        artifacts,
        tmp_path,
        argv=["python", str(script), *arguments],
        requirements=["example-exporter==1.2.3"],
        input={"capture": str(captured), "nested": {"enabled": True}},
    )

    result = exporter.export(artifacts)

    assert result.state is ExportState.SUCCEEDED, result.error
    assert result.detail["args"] == arguments
    assert result.detail["prefix"] == str(command_python.parent.parent)
    assert result.detail["can_import_gym"] is False
    assert result.detail["pythonpath"] is None
    assert result.detail["has_credential"] is True
    assert not Path(result.detail["cwd"]).exists()
    assert not sentinel.exists()
    assert isolated_command == [("example-exporter==1.2.3",)]
    request = json.loads(captured.read_text())
    assert request == {
        "schema_version": 1,
        "artifacts": {name: str(getattr(artifacts, name).absolute()) for name in ARTIFACT_FIELDS},
        "export_receipts": {},
        "input": {"capture": str(captured), "nested": {"enabled": True}},
    }
    assert "test-only-credential" not in captured.read_text()
    assert _receipt(artifacts) == before
    assert "command diagnostic" in capfd.readouterr().err


@pytest.mark.parametrize(
    ("source", "state", "exit_code", "detail", "error"),
    [
        ('print(\'{"state":"succeeded","detail":{"count":2}}\')', ExportState.SUCCEEDED, 0, {"count": 2}, None),
        (
            'print(\'{"state":"skipped","detail":{"reason":"done"}}\')',
            ExportState.SKIPPED,
            0,
            {"reason": "done"},
            None,
        ),
        (
            'print(\'{"state":"failed","error":"retry later","exit_code":7}\')',
            ExportState.FAILED,
            7,
            {},
            "retry later",
        ),
        ('print(\'{"state":"failed"}\')', ExportState.FAILED, 1, {}, "Command reported failure"),
        ('print(\'{"state":"succeeded"}\'); raise SystemExit(9)', ExportState.FAILED, 9, {}, "exited with code 9"),
    ],
)
def test_structured_outcomes_and_nonzero_process_exit(
    artifacts: RunArtifacts,
    tmp_path: Path,
    isolated_command: list[tuple[str, ...]],
    source: str,
    state: ExportState,
    exit_code: int,
    detail: dict[str, object],
    error: str | None,
) -> None:
    result = _exporter(artifacts, tmp_path, argv=["python", "-c", source]).export(artifacts)

    assert (result.state, result.exit_code, result.detail) == (state, exit_code, detail)
    if error:
        assert error in result.error
        assert "gym eval export command" in result.error
    else:
        assert result.error is None


@pytest.mark.parametrize(
    "output",
    [
        "",
        "not JSON",
        "{}",
        "[]",
        '{"state":"running"}',
        '{"state":"succeeded","detail":[]}',
        '{"state":"failed","error":2}',
        '{"state":"failed","exit_code":0}',
        '{"state":"failed","exit_code":true}',
        '{"state":"failed","exit_code":256}',
        '{"state":"failed","exit_code":512}',
        '{"state":"failed","exit_code":18446744073709551616}',
        '{"state":"succeeded","detail":{"n":NaN}}',
        '{"state":"succeeded","detail":{"n":1e999}}',
        '{"state":"succeeded","detail":{"n":-1e999}}',
        '{"state":"succeeded"}\n{"state":"succeeded"}',
    ],
)
def test_invalid_stdout_is_an_export_failure(
    artifacts: RunArtifacts, tmp_path: Path, isolated_command: list[tuple[str, ...]], output: str
) -> None:
    source = f"import sys; sys.stdout.write({output!r})"

    result = _exporter(artifacts, tmp_path, argv=["python", "-c", source]).export(artifacts)

    assert result.state is ExportState.FAILED
    assert 1 <= result.exit_code <= 255
    assert "gym eval export command" in result.error


def test_oversized_stdout_and_missing_executable_fail_without_crashing(
    artifacts: RunArtifacts, tmp_path: Path, isolated_command: list[tuple[str, ...]]
) -> None:
    too_large = _exporter(
        artifacts, tmp_path, argv=["python", "-c", "import sys; sys.stdout.write('x' * (1024 * 1024 + 1))"]
    ).export(artifacts)
    missing = _exporter(artifacts, tmp_path, argv=[str(tmp_path / "missing-executable")]).export(artifacts)

    assert too_large.state is ExportState.FAILED and "1 MiB" in too_large.error
    assert missing.state is ExportState.FAILED and "Could not launch command" in missing.error


def test_current_receipt_targets_the_exact_backend_run(
    artifacts: RunArtifacts, tmp_path: Path, isolated_command: list[tuple[str, ...]]
) -> None:
    receipt = _receipt(artifacts)
    path = artifacts.export_done_fpath("mlflow")
    path.write_text(json.dumps(receipt))
    source = "import json, sys; r=json.load(sys.stdin); print(json.dumps({'state':'succeeded','detail':r}))"

    result = _exporter(artifacts, tmp_path, argv=["python", "-c", source], required_exports=["mlflow"]).export(
        artifacts
    )

    assert result.state is ExportState.SUCCEEDED, result.error
    assert result.detail["export_receipts"] == {"mlflow": {"path": str(path), "receipt": receipt}}


@pytest.mark.parametrize("kind", ["missing", "live-id-only", "malformed", "stale", "invalid-identity"])
def test_unverified_delivery_never_installs_or_invokes_the_command(
    artifacts: RunArtifacts, tmp_path: Path, isolated_command: list[tuple[str, ...]], kind: str
) -> None:
    if kind == "live-id-only":
        artifacts.exporter_run_id_fpath("mlflow").write_text("opened-but-not-delivered")
    elif kind != "missing":
        receipt = _receipt(artifacts)
        if kind == "invalid-identity":
            receipt["run_id"] = ""
        artifacts.export_done_fpath("mlflow").write_text("{" if kind == "malformed" else json.dumps(receipt))
        if kind == "stale":
            artifacts.resolved_config_yaml_fpath.write_text("model: changed\n")

    result = _exporter(artifacts, tmp_path, required_exports=["mlflow"]).export(artifacts)

    assert result.state is ExportState.FAILED
    assert "gym eval export command" in result.error
    assert isolated_command == []


def test_rollouts_are_optional_but_incomplete_aggregate_metrics_block_the_command(
    artifacts: RunArtifacts,
    tmp_path: Path,
    isolated_command: list[tuple[str, ...]],
    caplog: LogCaptureFixture,
) -> None:
    artifacts.rollouts_jsonl_fpath.unlink()
    exporter = _exporter(artifacts, tmp_path)
    assert exporter.export(artifacts).state is ExportState.SUCCEEDED
    artifacts.aggregate_metrics_json_fpath.write_text('[{"agent_ref":{"name":"a"},"aggregation_error":"bad"}]')

    result = exporter.export(artifacts)

    assert result.state is ExportState.FAILED
    assert "Aggregation failed" in result.error
    assert "gym eval export command" in caplog.text
    assert isolated_command == [()]


@pytest.mark.parametrize(
    "failure", [ExporterEnvironmentError("cannot prepare environment"), RuntimeError("unexpected")]
)
def test_environment_failures_warn_and_offer_export_only_backfill(
    artifacts: RunArtifacts,
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: LogCaptureFixture,
    failure: Exception,
) -> None:
    def broken(venv_root: Path, name: str, requirements: tuple[str, ...]) -> Path:
        raise failure

    monkeypatch.setattr(isolated, "ensure_exporter_environment", broken)
    with caplog.at_level(logging.WARNING, logger="nemo_gym.artifacts.exporters.command"):
        result = _exporter(artifacts, tmp_path).export(artifacts)

    assert result.state is ExportState.FAILED
    assert "gym eval export command" in result.error
    assert "evaluation does not need to run again" in caplog.text
    assert artifacts.aggregate_metrics_json_fpath.read_text() == "[]"


def _process_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    status = Path(f"/proc/{pid}/stat")
    # Linux can keep an already killed orphan as a zombie until its parent reaps it.
    if not status.exists():
        return True
    try:
        return status.read_text().split(") ", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(os.name != "posix", reason="Process-group cleanup requires POSIX signals")
@pytest.mark.parametrize("timeout", [True, False], ids=["deadline", "completed-parent"])
def test_command_process_group_is_stopped_including_background_children(
    artifacts: RunArtifacts, tmp_path: Path, isolated_command: list[tuple[str, ...]], timeout: bool
) -> None:
    pid_file = tmp_path / "pids.json"
    source = (
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(pid_file)!r}).write_text(json.dumps([os.getpid(), p.pid]))\n"
        + ("time.sleep(60)\n" if timeout else "print(json.dumps({'state':'succeeded'}))\n")
    )

    result = _exporter(artifacts, tmp_path, argv=["python", "-c", source], timeout_s=1).export(artifacts)

    pids = json.loads(pid_file.read_text())
    try:
        deadline = time.monotonic() + 3
        while any(_process_is_running(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not any(_process_is_running(pid) for pid in pids)
        assert result.state is (ExportState.FAILED if timeout else ExportState.SUCCEEDED)
        if timeout:
            assert "deadline" in result.error
    finally:
        for pid in pids:
            if _process_is_running(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required to build an exporter environment")
def test_command_works_through_the_real_uv_environment_without_dependencies(
    artifacts: RunArtifacts, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))

    result = _exporter(artifacts, tmp_path).export(artifacts)

    assert result.state is ExportState.SUCCEEDED, result.error
