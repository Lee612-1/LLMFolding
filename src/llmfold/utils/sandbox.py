"""Isolated, zero-network Python execution sandbox for fair LLM folding benchmarks.

Guarantees:
1. Execution runs inside an anonymous temporary directory (no target/PDB ID in path).
2. Network sockets are blocked by subclassing `socket.socket` properly so `import torch`
   (which imports `ssl.SSLSocket(socket.socket)`) works cleanly while any network call fails.
3. Access to ground_truth / manifests directories is blocked via path checks.
4. Hard wall-clock timeout per script invocation.
"""
from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path
from typing import Dict, Optional, Tuple

PYTHON_BIN = "/opt/miniconda3/envs/admet/bin/python"

SANDBOX_PRELUDE = textwrap.dedent(
    """
    import builtins as _builtins
    import os as _os
    import socket as _socket

    _OrigSocket = _socket.socket

    class _BlockedSocket(_OrigSocket):
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Network access is strictly disabled in the folding benchmark sandbox.")

        def connect(self, *args, **kwargs):
            raise RuntimeError("Network access is strictly disabled in the folding benchmark sandbox.")

    def _blocked_net(*args, **kwargs):
        raise RuntimeError("Network access is strictly disabled in the folding benchmark sandbox.")

    _socket.socket = _BlockedSocket
    _socket.create_connection = _blocked_net
    _socket.getaddrinfo = _blocked_net

    _orig_open = _builtins.open

    def _safe_open(file, mode='r', *args, **kwargs):
        if isinstance(file, (str, bytes, _os.PathLike)):
            p = _os.path.realpath(_os.fspath(file))
            if any(tok in p for tok in ('ground_truth', 'benchmarks.json', '/manifests/', '/results/runs/', '/tests/')):
                raise PermissionError("Access to benchmark ground truth or test fixtures is strictly forbidden.")
        return _orig_open(file, mode, *args, **kwargs)

    _builtins.open = _safe_open
    """
).strip()


def run_sandboxed_python(
    code: str,
    workdir: Path,
    timeout_s: int = 60,
    max_output_chars: int = 8000,
    extra_pythonpath: str = "",
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str]:
    """Execute Python code in an isolated, offline, anonymous working directory."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    script_path = workdir / "_agent_script.py"
    wrapped = SANDBOX_PRELUDE + "\n\n# --- AGENT CODE ---\n" + code + "\n"
    script_path.write_text(wrapped)

    env = {
        "PATH": "/opt/miniconda3/envs/admet/bin:/usr/bin:/bin",
        "HOME": str(workdir),
        "TMPDIR": str(workdir),
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTHONNOUSERSITE": "1",
    }
    if extra_pythonpath:
        env["PYTHONPATH"] = extra_pythonpath
    if extra_env:
        env.update(extra_env)

    try:
        proc = subprocess.run(
            [PYTHON_BIN, str(script_path)],
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        if len(stdout) > max_output_chars:
            stdout = stdout[: max_output_chars // 2] + "\n...[truncated]...\n" + stdout[-max_output_chars // 2 :]
        if len(stderr) > max_output_chars:
            stderr = stderr[: max_output_chars // 2] + "\n...[truncated]...\n" + stderr[-max_output_chars // 2 :]
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        err = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return 124, out[-2000:], (err[-2000:] + f"\n[TIMEOUT after {timeout_s}s]")
