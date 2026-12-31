"""Run a person's own program natively: a child process of this Python, which has Greenware.

Proposal for M0: the program sees this environment's packages. Installing each program's declared
packages through uv comes with the container runner in M1.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from greenware.errors import GreenwareError
from greenware.scratch import scratch_directory

TIMEOUT_S = 300
_STANDBY_LOCK = threading.Lock()
_STANDBY: tuple[subprocess.Popen[str], dict[str, str]] | None = None
_REUSE: "_ReuseWorker | None" = None
_SEEN_STANDBY = False


class _ReuseWorker:
    """Persistent child-process runner used when GREENWARE_TEST_REUSE_CHILD=1."""

    def __init__(self, env: dict[str, str]) -> None:
        self.env = env
        self._stderr = tempfile.TemporaryFile(mode="w+b", prefix="gw-reuse-err-")
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "greenware.run.child", "--reuse"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                text=True,
                encoding="utf-8",
                cwd=tempfile.gettempdir(),
                env=env,
            )
        except OSError:
            self._stderr.close()
            raise

    def alive(self) -> bool:
        return self._proc.poll() is None

    def _stderr_offset(self) -> int:
        try:
            self._stderr.flush()
            return self._stderr.seek(0, os.SEEK_END)
        except OSError:
            return 0

    def stderr_tail(self, since: int = 0) -> str:
        try:
            self._stderr.flush()
            size = self._stderr.seek(0, os.SEEK_END)
            start = max(since, size - 2048)
            self._stderr.seek(start)
            return self._stderr.read(size - start).decode("utf-8", errors="replace").strip()
        except OSError:
            return ""

    def close(self, *, force: bool = False) -> None:
        _close_proc(self._proc, force=force)
        try:
            self._stderr.close()
        except OSError:
            pass

    def call(self, job: str, timeout_s: float) -> tuple[bool, str]:
        """Run one job; returns (should_exit, stderr_tail). Raises subprocess.TimeoutExpired on timeout."""
        if not self.alive() or self._proc.stdin is None or self._proc.stdout is None:
            _close_proc(self._proc)
            err = self.stderr_tail()
            self.close()
            return True, err
        err_pos = self._stderr_offset()
        result_q: queue.Queue[tuple[str, object]] = queue.Queue()

        def exchange() -> None:
            try:
                self._proc.stdin.write(job)
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                if not line:
                    result_q.put(("eof", None))
                else:
                    result_q.put(("ok", json.loads(line)))
            except Exception as exc:
                result_q.put(("err", exc))

        t = threading.Thread(target=exchange, daemon=True)
        t.start()
        try:
            kind, val = result_q.get(timeout=timeout_s)
        except queue.Empty:
            # Kill the child and let `exchange` exit BEFORE closing pipes so Windows ReadFile unblocks immediately.
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
            t.join(timeout=1.0)
            self.close(force=True)
            raise subprocess.TimeoutExpired(self._proc.args, timeout_s) from None
        if kind == "ok":
            return bool(val.get("exit")), ""
        # Wait for the child to finish flushing stderr before reading its crash tail.
        t.join(timeout=1.0)
        _close_proc(self._proc)
        err = self.stderr_tail(since=err_pos)
        self.close()
        return True, err


def _close_proc(proc: subprocess.Popen[str], *, force: bool = False) -> None:
    if proc.poll() is None:
        try:
            if force:
                proc.kill()
            else:
                proc.terminate()
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass


def _close_standby() -> None:
    global _STANDBY, _REUSE
    with _STANDBY_LOCK:
        held, _STANDBY = _STANDBY, None
        reuse, _REUSE = _REUSE, None
    if held is not None:
        _close_proc(held[0])
    if reuse is not None:
        reuse.close()


atexit.register(_close_standby)


def _run_reused(job: str, env: dict[str, str], timeout_s: float) -> str:
    global _REUSE
    with _STANDBY_LOCK:
        worker = _REUSE
        if worker is not None and (not worker.alive() or worker.env != env):
            worker.close()
            worker = None
            _REUSE = None
        if worker is None:
            worker = _ReuseWorker(env)
            _REUSE = worker
        try:
            should_exit, err = worker.call(job, timeout_s)
        except subprocess.TimeoutExpired:
            _REUSE = None
            raise
        if should_exit:
            worker.close()
            _REUSE = None
        return err


def _spawn_standby(env: dict[str, str]) -> tuple[subprocess.Popen[str], dict[str, str]] | None:
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "greenware.run.child", "--standby"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=tempfile.gettempdir(),
            env=env,
        )
        return proc, env
    except OSError:
        return None


def _take_standby(env: dict[str, str]) -> subprocess.Popen[str] | None:
    """Return a live pre-warmed one-shot child matching `env`, and spawn its replacement in the background.
    Skips pre-spawning on the very first run so single-shot CLI invocations pay zero standby overhead."""
    global _STANDBY, _SEEN_STANDBY
    stale: subprocess.Popen[str] | None = None
    taken: subprocess.Popen[str] | None = None
    with _STANDBY_LOCK:
        held = _STANDBY
        if held is not None:
            proc, held_env = held
            if proc.poll() is None and held_env == env:
                taken = proc
            else:
                stale = proc
        if _SEEN_STANDBY:
            _STANDBY = _spawn_standby(env)
        else:
            _STANDBY = None
            _SEEN_STANDBY = True
    if stale is not None:
        _close_proc(stale)
    return taken


_PLAIN = ("give each value in params as text, a number, True or False, None, or a list or dict of those, "
          "as the program's PARAMS holds it")


def _plain(value):
    """A value JSON has no form for, in its plain form: NumPy's numbers and arrays, and any mapping."""
    import collections.abc

    import numpy as np

    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    if isinstance(value, collections.abc.Mapping):
        return dict(value)
    raise TypeError(type(value).__name__)


def _sent(params) -> str:
    """params as the program's process is given them: JSON. A value with no JSON form is refused by its name; the SDK
    alone can send one, since the command line and MCP carry JSON already."""
    from greenware.record.plain import plain_fault

    try:
        sent = json.dumps(dict(params), default=_plain)
        given = json.loads(sent)
    except (TypeError, ValueError):
        pass
    except RecursionError:
        raise GreenwareError("BAD_ARGUMENT", "params is nested too deep", _PLAIN) from None
    else:
        for name, value in given.items():
            if fault := plain_fault(name, finite=False) or plain_fault(value, finite=False):
                raise GreenwareError("BAD_ARGUMENT", f"params gives {name!r} a value that {fault}",
                                     f"give {name!r} a simpler value, as the program's PARAMS holds it")
        return sent
    from greenware.ops.table import _shown

    for name, value in dict(params).items():
        if not isinstance(name, str):
            raise GreenwareError("BAD_ARGUMENT", f"params has the name {_shown(name)}, which is not text",
                                 "name each value in params as the program's PARAMS names it, in text") from None
        try:
            json.dumps(value, default=_plain)
        except (TypeError, ValueError):
            raise GreenwareError("BAD_ARGUMENT", f"params gives {name!r} as {_shown(value)}, which a program's "
                                 "PARAMS cannot hold", _PLAIN) from None
    raise GreenwareError("BAD_ARGUMENT", "params cannot be sent to the program", _PLAIN)


def run_program(program: Path, params: dict, *, packages: Path | None = None,
                helper_dirs: tuple[Path, ...] = ()) -> dict:
    sent = _sent(params)
    with scratch_directory(prefix="gw-run-", program=program) as tmp:
        given, out = Path(tmp) / "params.json", Path(tmp) / "record.json"
        given.write_text(sent, encoding="utf-8")  # a file: Windows takes no command longer than 32,767 characters
        env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        if packages is not None:
            env["PYTHONPATH"] = os.pathsep.join([str(packages), *filter(None, [env.get("PYTHONPATH")])])
        helpers = [str(Path(d).resolve()) for d in helper_dirs]
        use_reuse = packages is None and os.environ.get("GREENWARE_TEST_REUSE_CHILD") == "1" and os.environ.get("GREENWARE_NO_STANDBY") != "1"
        if use_reuse:  # pytest renames this for every test, which would make the held worker look out of date
            env.pop("PYTEST_CURRENT_TEST", None)
        use_standby = not use_reuse and packages is None and os.environ.get("GREENWARE_NO_STANDBY") != "1"
        standby_proc = _take_standby(env) if use_standby else None
        stderr = ""
        try:
            if use_reuse:
                job = json.dumps({"program": str(program), "given": str(given), "out": str(out),
                                  "cwd": str(program.parent), "helpers": helpers}) + "\n"
                stderr = _run_reused(job, env, TIMEOUT_S)
            elif standby_proc is not None:
                job = json.dumps({"program": str(program), "given": str(given), "out": str(out),
                                  "cwd": str(program.parent), "helpers": helpers}) + "\n"
                try:
                    _, stderr = standby_proc.communicate(job, timeout=TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    standby_proc.kill()
                    standby_proc.communicate()
                    raise
            else:
                cold_env = {**env, "GREENWARE_HELPER_DIRS": os.pathsep.join(helpers)} if helpers else env
                proc = subprocess.run(
                    [sys.executable, "-m", "greenware.run.child", str(program), str(given), str(out)],
                    capture_output=True, text=True, timeout=TIMEOUT_S, env=cold_env, cwd=program.parent,
                )
                stderr = proc.stderr or ""
        except subprocess.TimeoutExpired:
            if out.with_suffix(".functions").exists():  # M2-06: drawing for its functions runs in this time too
                raise GreenwareError("PROGRAM_TIMEOUT", f"the program ran longer than {TIMEOUT_S} s, and that time "
                                     "includes drawing every part whose colours or values come from a function, at "
                                     "each level, and calling the function", "give fewer parts a function, or make "
                                     "the function cheaper; a constant in values= costs nothing here")
            raise GreenwareError("PROGRAM_TIMEOUT", f"the program ran longer than {TIMEOUT_S} s",
                                 "make the program faster, or build fewer parts")
        if not out.exists():
            tail = stderr.strip().splitlines()[-1:] or ["no output"]
            raise GreenwareError("PROGRAM_CRASHED", f"the program stopped: {tail[0][:300]}",
                                 "run the program with python to see the full error")
        result = json.loads(out.read_text(encoding="utf-8"))
        bin_path = out.with_suffix(".bin")
        binary = None
        if bin_path.is_file():
            from greenware.record.limits import LIMITS

            with bin_path.open("rb") as stream:
                binary = stream.read(LIMITS["binary_bytes"] + 1)
            if len(binary) > LIMITS["binary_bytes"]:
                raise GreenwareError("BAD_RECORD", "binary parts exceed the file size limit", "use fewer mesh vertices")
    if "error" in result:
        e = result["error"]
        # The child writes a step for every refusal (run/child.py); the general one stands in should one be blank.
        raise GreenwareError(e["code"], e["message"], e.get("next") or "change the program as the message says, then build again")
    ok = result["ok"]
    if binary is not None:
        ok["_binary"] = binary
    return ok
