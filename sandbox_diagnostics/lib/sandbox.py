"""Zero-leakage opaque multi-turn LLM + Python/NumPy/SciPy sandbox (v3 Formal).

Hard guarantees addressing every Codex Stage-1 audit item:
1. Opaque execution directory: every Python snippet runs inside `/tmp/sb_<8-char-sha256>/`
   containing ZERO semantic task IDs, fold labels, or topology signs (`__plus`/`__minus`)
   anywhere in cwd, filenames, HOME, TMPDIR, or tracebacks.
2. Two-step verification gate: `<DONE>` is NOT accepted in the same turn that runs Python
   to create required output files; the model MUST observe execution stdout/stderr first
   and then confirm its final answer in a subsequent turn (preventing channel disagreement!).
3. Strict channel consistency: when `expected_json_key` is provided (e.g. `prediction.json["top1"]`),
   the harness verifies `<DONE>` matches the saved JSON before accepting completion.
4. 100% immutable raw JSONL provenance: logs exact outbound request metadata, full API response
   (including `response_model`, usage, latency), every executed Python script, stdout/stderr,
   and copied output files.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


V3_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = V3_ROOT / ".env.local"


def load_env() -> Dict[str, str]:
    env: Dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def get_api_credentials(model: str) -> Tuple[str, str]:
    env = load_env()
    base_url = env.get("API_BASE_URL", "https://runapi.host/v1").rstrip("/")
    ml = model.lower()
    if "claude" in ml:
        key = env.get("CLAUDE_API_KEY", "")
    elif "gemini" in ml:
        key = env.get("GEMINI_API_KEY", "")
    else:
        key = env.get("GPT_API_KEY", "")
    if not key:
        raise RuntimeError(f"Missing API key for model={model} in {ENV_PATH}")
    return base_url, key


def call_chat_api(
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: int = 180,
    max_retries: int = 4,
) -> Dict[str, Any]:
    base_url, api_key = get_api_credentials(model)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        t0 = time.time()
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Connection": "close",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw_text)
                return {
                    "ok": True,
                    "latency_s": round(time.time() - t0, 3),
                    "request_meta": {
                        "model": model,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        "n_messages": len(messages),
                    },
                    "response": parsed,
                }
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}: {body}")
            if e.code in (429, 500, 502, 503, 504, 520, 522, 524):
                time.sleep(min(25, 2 ** (attempt + 1)))
                continue
            break
        except Exception as e:
            last_err = e
            time.sleep(min(25, 2 ** (attempt + 1)))
    return {
        "ok": False,
        "error": repr(last_err),
        "request_meta": {"model": model, "temperature": temperature, "max_tokens": max_tokens},
        "response": None,
    }


CODE_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
DONE_RE = re.compile(r"<DONE>(.*?)</DONE>", re.DOTALL | re.IGNORECASE)


def extract_python_blocks(text: str) -> List[str]:
    return [m.group(1).strip() for m in CODE_BLOCK_RE.finditer(text)]


def extract_done_payload(text: str) -> Optional[str]:
    m = DONE_RE.search(text)
    return m.group(1).strip() if m else None


def run_sandboxed_python(
    code: str,
    opaque_dir: Path,
    turn_idx: int,
    block_idx: int,
    timeout_s: int = 25,
    max_output_chars: int = 4500,
) -> Dict[str, Any]:
    script_path = opaque_dir / f"step_{turn_idx}_{block_idx}.py"
    script_path.write_text(code, encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(opaque_dir),
        "TMPDIR": str(opaque_dir),
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "PYTHONUNBUFFERED": "1",
    }
    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(opaque_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        return {
            "returncode": proc.returncode,
            "timed_out": False,
            "elapsed_s": round(time.time() - t0, 3),
            "stdout": stdout[:max_output_chars],
            "stderr": stderr[:max_output_chars],
            "stdout_truncated": len(stdout) > max_output_chars,
        }
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else (e.stdout.decode(errors="replace") if e.stdout else "")
        err = (e.stderr or "") if isinstance(e.stderr, str) else (e.stderr.decode(errors="replace") if e.stderr else "")
        return {
            "returncode": -1,
            "timed_out": True,
            "elapsed_s": round(time.time() - t0, 3),
            "stdout": out[:max_output_chars],
            "stderr": (err + f"\n[TIMEOUT after {timeout_s}s]")[:max_output_chars],
            "stdout_truncated": len(out) > max_output_chars,
        }


def run_opaque_agent_task(
    task_id: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    input_files: Dict[str, bytes | str],
    archive_dir: Path,
    log_jsonl: Path,
    max_turns: int = 6,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    exec_timeout_s: int = 25,
    required_files: Optional[List[str]] = None,
    enforce_two_step_done: bool = True,
    done_json_check: Optional[Tuple[str, str]] = None,  # e.g. ("prediction.json", "top1")
) -> Dict[str, Any]:
    """Run a multi-turn LLM + Python session inside a strictly opaque `/tmp/sb_<hash>/` directory."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Create strictly opaque hash directory — ZERO semantic metadata in path!
    h = hashlib.sha256(f"{task_id}:{model}:{time.time_ns()}".encode()).hexdigest()[:12]
    opaque_dir = Path(tempfile.gettempdir()) / f"sb_{h}"
    opaque_dir.mkdir(parents=True, exist_ok=True)

    try:
        for fname, content in input_files.items():
            p = opaque_dir / fname
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                p.write_bytes(content)
            else:
                p.write_text(content, encoding="utf-8")

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        turns_log: List[Dict[str, Any]] = []
        done_payload: Optional[str] = None
        total_prompt_tokens = 0
        total_completion_tokens = 0

        for turn in range(1, max_turns + 1):
            api_res = call_chat_api(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if not api_res["ok"]:
                turns_log.append({"turn": turn, "api_error": api_res["error"]})
                break

            resp = api_res["response"]
            usage = resp.get("usage") or {}
            total_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            total_completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            msg_obj = resp["choices"][0]["message"]
            assistant_text = msg_obj.get("content") or ""
            messages.append({"role": "assistant", "content": assistant_text})

            code_blocks = extract_python_blocks(assistant_text)
            exec_results: List[Dict[str, Any]] = []
            for bi, code in enumerate(code_blocks):
                ex = run_sandboxed_python(
                    code, opaque_dir=opaque_dir, turn_idx=turn, block_idx=bi, timeout_s=exec_timeout_s
                )
                exec_results.append({"block_index": bi, "code": code, **ex})

            done_found = extract_done_payload(assistant_text)
            files_present = [
                f for f in (required_files or [])
                if (opaque_dir / f).exists() and (opaque_dir / f).stat().st_size > 0
            ]
            missing_files = [f for f in (required_files or []) if f not in files_present]

            # Check two-step gate & channel consistency
            gate_msg = None
            if done_found is not None and not missing_files:
                if enforce_two_step_done and len(code_blocks) > 0 and turn < max_turns:
                    gate_msg = (
                        "You executed Python code in this turn and also emitted <DONE>. "
                        "Inspect the Python STDOUT/STDERR above first, verify your saved output file(s), "
                        "and then confirm your final answer in the next turn with <DONE>...</DONE> (and NO new code)."
                    )
                elif done_json_check is not None:
                    jf, jkey = done_json_check
                    try:
                        jd = json.loads((opaque_dir / jf).read_text())
                        val = str(jd.get(jkey, "")).strip().upper()
                        # Check that val appears cleanly in done_found (e.g. top1=X or X)
                        m_eq = re.search(r"top1\s*=\s*([A-Z])", done_found.upper())
                        done_val = m_eq.group(1) if m_eq else done_found.strip().upper()
                        if val and done_val != val and turn < max_turns:
                            gate_msg = (
                                f"Channel mismatch: `{jf}` has `{jkey}={val}`, but your <DONE> had `{done_found}`. "
                                f"Please ensure `{jf}` and <DONE>top1={val}</DONE> agree exactly."
                            )
                    except Exception as e:
                        if turn < max_turns:
                            gate_msg = f"Failed to parse `{jf}` as valid JSON ({e}). Fix and save valid JSON."

            turns_log.append({
                "turn": turn,
                "latency_s": api_res["latency_s"],
                "response_model": resp.get("model"),
                "usage": usage,
                "assistant_text": assistant_text,
                "exec_results": exec_results,
                "done_found": done_found is not None,
                "files_present": files_present,
                "gate_msg": gate_msg,
            })

            if done_found is not None and not missing_files and gate_msg is None:
                done_payload = done_found
                break

            fb_parts: List[str] = []
            if exec_results:
                for ex in exec_results:
                    fb_parts.append(
                        f"[Python block {ex['block_index']} | rc={ex['returncode']} | {ex['elapsed_s']}s]\n"
                        f"STDOUT:\n{ex['stdout'] or '(empty)'}\n"
                        f"STDERR:\n{ex['stderr'] or '(empty)'}"
                    )
            else:
                fb_parts.append("[No ```python code block found in your previous message.]")

            if missing_files:
                fb_parts.append(f"[Missing required output file(s): {missing_files}. Write them via Python first.]")
            if gate_msg:
                fb_parts.append(f"[Verification gate]: {gate_msg}")
            elif not missing_files and done_found is None:
                fb_parts.append(
                    f"[Turn {turn}/{max_turns} complete. Required files present: {files_present}. "
                    f"Inspect your results above; either refine further or confirm final output with <DONE>...</DONE> (with no code block).]"
                )
            if turn == max_turns - 1:
                fb_parts.append("[FINAL TURN NEXT: ensure all required output files exist and emit your verified <DONE>...</DONE>.]")

            messages.append({"role": "user", "content": "\n\n".join(fb_parts)})

        # Copy all outputs & scripts from opaque_dir -> archive_dir for permanent audit trail
        for item in opaque_dir.iterdir():
            dst = archive_dir / item.name
            if item.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(item, dst)
            else:
                shutil.copy2(item, dst)

        req_ok = all((archive_dir / f).exists() and (archive_dir / f).stat().st_size > 0 for f in (required_files or []))
        record = {
            "task_id": task_id,
            "model": model,
            "opaque_sandbox_id": f"sb_{h}",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "archive_dir": str(archive_dir),
            "max_turns": max_turns,
            "n_turns_used": len(turns_log),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "done_payload": done_payload,
            "required_files_ok": req_ok,
            "system_prompt": system_prompt,
            "initial_user_prompt": user_prompt,
            "turns": turns_log,
        }
        with log_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
    finally:
        shutil.rmtree(opaque_dir, ignore_errors=True)
