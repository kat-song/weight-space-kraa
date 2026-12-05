"""Run reader-model code against a weights file, following the blog's Exp 3 rules.

Each run is a fresh process with `np` imported and `W` (dict of arrays) preloaded.
Runs are time-limited and their output is cut to a fixed length.

On macOS the process runs under `sandbox-exec` with no network access, no writes
outside its own run folder, and no reads of the user's home folder except the
weights, the run folder and the Python install. The environment is stripped, so
API keys are never visible to the reader's code.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_PRELUDE = """\
import sys
import numpy as np
W = dict(np.load(sys.argv[1]))
_code = open(sys.argv[2]).read()
exec(compile(_code, "run.py", "exec"), {"np": np, "W": W, "__name__": "__main__"})
"""

# Crude markers of a forward pass. Hits are logged for manual review, never auto-rejected
# (the blog audited every run by hand).
_FORWARD_MARKERS = [r"softmax", r"np\.exp\(", r"layer_norm", r"maximum\(0", r"gelu", r"\btanh\b", r"erf\("]


@dataclass
class RunResult:
    output: str
    seconds: float
    timed_out: bool
    returncode: int
    forward_pass_flags: list[str]


def _profile(run_dir: Path, weights: Path, python_roots: list[Path]) -> str:
    home = Path.home()
    # Only the one weights file is readable: its folder also holds full checkpoints and ground truth.
    reads = f'(allow file-read* (literal "{weights}"))'
    reads += "".join(f'(allow file-read* (subpath "{p}"))' for p in [run_dir, *python_roots])
    return (
        "(version 1)(allow default)(deny network*)"
        "(deny file-write*)"
        f'(allow file-write* (subpath "{run_dir}"))(allow file-write* (literal "/dev/null"))'
        f'(deny file-read* (subpath "{home}"))(allow file-read-metadata)' + reads
    )


def _python_roots() -> list[Path]:
    roots = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), Path(sys.executable).resolve().parent.parent}
    return sorted(roots)


def run_code(code: str, weights_npz: Path, timeout_s: int = 600, max_chars: int = 20_000) -> RunResult:
    import time

    weights_npz = Path(weights_npz).resolve()
    run_dir = Path(tempfile.mkdtemp(prefix="wsp-run-")).resolve()
    try:
        (run_dir / "prelude.py").write_text(_PRELUDE)
        (run_dir / "code.py").write_text(code)
        cmd = [sys.executable, "-I", "-B", str(run_dir / "prelude.py"), str(weights_npz), str(run_dir / "code.py")]
        if sys.platform == "darwin" and shutil.which("sandbox-exec"):
            cmd = ["sandbox-exec", "-p", _profile(run_dir, weights_npz, _python_roots()), *cmd]
        env = {"PATH": "/usr/bin:/bin", "TMPDIR": str(run_dir), "HOME": str(run_dir), "OMP_NUM_THREADS": "4", "KMP_WARNINGS": "0"}
        start = time.time()
        try:
            proc = subprocess.run(cmd, cwd=run_dir, env=env, capture_output=True, text=True, timeout=timeout_s)
            out, rc, timed_out = proc.stdout + proc.stderr, proc.returncode, False
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or "") if isinstance(e.stdout, str) else (e.stdout or b"").decode(errors="replace")
            out += f"\n[run stopped after {timeout_s} s]"
            rc, timed_out = -1, True
        seconds = time.time() - start
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
    if len(out) > max_chars:
        out = out[:max_chars] + f"\n[output cut at {max_chars:,} characters]"
    flags = [m for m in _FORWARD_MARKERS if re.search(m, code)]
    return RunResult(out, round(seconds, 2), timed_out, rc, flags)


def extract_code(reply: str) -> str | None:
    """The single ```python block in a reply, or None if the reply is a final answer."""
    blocks = re.findall(r"```python\s*\n(.*?)```", reply, flags=re.S)
    return blocks[0] if len(blocks) == 1 else (blocks[0] if blocks else None)
