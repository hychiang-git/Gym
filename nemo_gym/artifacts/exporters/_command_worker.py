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
"""Standard-library-only worker for a shell-free JSON command in an exporter environment."""

import json
import math
import os
import signal
import subprocess
import tempfile
from types import FrameType
from typing import Never, cast


MAX_RESULT_BYTES = 1024 * 1024


def _reject_constant(value: str) -> Never:
    raise ValueError(f"Nonfinite JSON value: {value}")


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Remove descendants too, including a background child left by a command that already exited."""
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        elif process.poll() is None:
            process.kill()
    except ProcessLookupError:
        pass
    process.wait()


def _terminate(signum: int, frame: FrameType | None) -> Never:
    # Let the finally block clean up the independently running command group.
    raise SystemExit(128 + signum)


def run(payload: dict[str, object]) -> dict[str, object]:
    """Execute one command with JSON stdin and a bounded, structured export outcome on stdout."""
    argv = cast(list[str], payload["argv"])
    timeout = float(cast(float, payload["timeout_s"]))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_s must be finite and positive")
    request = json.dumps(payload["request"], allow_nan=False).encode()
    process: subprocess.Popen[bytes] | None = None
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        # A file bounds memory even when a broken command writes far more than its result limit.
        with tempfile.TemporaryFile() as output:
            try:
                process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=output, start_new_session=True)
                process.communicate(input=request, timeout=timeout)
            except subprocess.TimeoutExpired:
                return {"state": "failed", "error": f"Command exceeded its {timeout:g}s deadline."}
            except OSError as exc:
                return {"state": "failed", "error": f"Could not launch command ({type(exc).__name__})."}
            finally:
                if process is not None:
                    _stop(process)
            if process.returncode:
                return {
                    "state": "failed",
                    "exit_code": max(1, process.returncode),
                    "error": f"Command exited with code {process.returncode}; see its stderr for details.",
                }
            output.seek(0)
            raw = output.read(MAX_RESULT_BYTES + 1)
        if len(raw) > MAX_RESULT_BYTES:
            return {"state": "failed", "error": "Command result exceeds the 1 MiB JSON limit."}
        try:
            result = json.loads(raw.decode(errors="replace"), parse_constant=_reject_constant)
            json.dumps(result, allow_nan=False)  # Finite literals such as 1e999 can overflow during decoding.
        except ValueError:
            return {"state": "failed", "error": "Command stdout must contain one JSON export outcome."}
        if (
            not isinstance(result, dict)
            or result.get("state") not in ("succeeded", "skipped", "failed")
            or not isinstance(result.get("detail", {}), dict)
            or result.get("error") is not None
            and not isinstance(result["error"], str)
        ):
            return {"state": "failed", "error": "Command returned an invalid JSON export outcome."}
        if result["state"] == "failed":
            code = result.get("exit_code", 1)
            if type(code) is not int or not 1 <= code <= 255:
                # The CLI exits with this code; multiples of 256 would become success on POSIX.
                return {"state": "failed", "error": "Command failure needs an integer exit_code from 1 to 255."}
            return {**result, "exit_code": code, "error": result.get("error") or "Command reported failure."}
        return result
    finally:
        signal.signal(signal.SIGTERM, previous)
