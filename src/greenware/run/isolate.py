"""Docker execution for received programs. The client gets only a disposable, verified snapshot."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Timer
import uuid

from greenware.errors import GreenwareError
from greenware.record.limits import LIMITS
from greenware.record.received import INPUT_BYTES, INPUT_COUNT, RECORD_BYTES

TIMEOUT_S = 120
_HEADER = struct.Struct("!QQ")
MAX_OUTPUT = _HEADER.size + RECORD_BYTES + LIMITS["binary_bytes"]
_IMAGE = re.compile(r"sha256:[a-f0-9]{64}")
_NEXT = "Review the bundle with greenware trust --bundle <folder>. Prepare the local runtime before retrying."


def _refuse(message):
    return GreenwareError("UNTRUSTED_PROGRAM", message, _NEXT)


def _invalid():
    return GreenwareError("BAD_RECORD", "The isolated program returned an invalid or oversized record.",
                          "Use first-look for a complete data bundle, or ask its author to rebuild it.")


def _registry():
    from greenware.ops.trust import _record
    from greenware.run.recipe import _compiler_digest
    return _record().parent / "runtimes" / _compiler_digest()


def config_path(lock=b""):
    # If the owner replaces the base, no program layer on the old image may be selected.
    parent = image_for(b"").encode() if lock else b""
    return _registry() / (hashlib.sha256(parent + lock).hexdigest() + ".id")


def configured():
    return config_path().is_file()


def image_for(lock):
    try:
        with config_path(lock).open("r", encoding="ascii") as stream:
            image = stream.readline(100).strip()
        if _IMAGE.fullmatch(image):
            return image
    except (OSError, ValueError):
        pass
    if lock:
        raise _refuse("No local image was prepared for this exact package lock.")
    raise _refuse("No pinned local Docker image is available for this Greenware version.")


def docker(config: Path) -> list[str]:
    executable = shutil.which("docker")
    if not executable or not Path(executable).is_absolute() or Path(executable).resolve().is_relative_to(Path.cwd()):
        raise _refuse("A local Docker installation is required to run an untrusted program.")
    default = "npipe:////./pipe/docker_engine" if os.name == "nt" else "unix:///var/run/docker.sock"
    endpoint = os.environ.get("DOCKER_HOST") or default
    if not endpoint.startswith(("unix:///", "npipe:////./pipe/")):
        raise _refuse("The program runner requires a local Docker socket.")
    return [executable, "--config", str(config), "--host", endpoint]


def arguments(name, folder, image):
    if not _IMAGE.fullmatch(image) or any(char in str(folder) for char in ',\"\r\n'):
        raise _refuse("The image id or temporary folder is unsuitable for a read-only mount.")
    return [
        "run", "--rm", "--name", name, "--pull=never", "--network=none", "--read-only",
        "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--pids-limit=64", "--cpus=1.5", "--memory=1024m", "--memory-swap=1024m",
        "--ulimit=nofile=256:256", "--ulimit=core=0:0", "--log-driver=none",
        "--ipc=none", "--tmpfs=/output:rw,nosuid,nodev,noexec,size=144m,mode=1777",
        "--mount", f"type=bind,source={folder},target=/request,readonly,bind-recursive=disabled",
        "--entrypoint=python", image, "-B", "-s", "-P", "-m", "greenware.run.inside",
    ]


def _invoke(client, args, name, *, limit=MAX_OUTPUT, seconds=TIMEOUT_S):
    # Pipe output incrementally. Never wait for an unbounded communicate() buffer.
    # A deadline applies even while the worker is silent or its pipe stays open.
    expired = Event()
    proc = None

    def stop():
        if proc is not None and proc.poll() is None:
            proc.kill()
        try:
            subprocess.run([*client, "rm", "-f", name], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def expire():
        expired.set()
        stop()

    timer = Timer(seconds, expire)
    try:
        proc = subprocess.Popen([*client, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)
        timer.start()
        with proc.stdout:
            data = proc.stdout.read(limit + 1)
        if len(data) > limit:
            stop()
            raise _invalid()
        code = proc.wait()
        if expired.is_set():
            raise GreenwareError("PROGRAM_TIMEOUT", f"The isolated program exceeded {seconds} seconds.",
                                 "Reduce its work or ask the author for a smaller version.")
        if code in (125, 126, 127):
            raise _refuse("Docker could not start the local pinned image. Native execution was refused.")
        if code:
            raise GreenwareError("PROGRAM_CRASHED", f"The isolated program stopped with exit {code}.",
                                 "Check its dependencies and memory use. The limit is 1024 MiB.")
        return data
    except OSError:
        stop()
        raise _refuse("Docker did not return the isolated result.") from None
    finally:
        timer.cancel()
        if timer.ident is not None:
            timer.join()
        if proc is not None and proc.poll() is None:
            stop()
        if proc is not None:
            proc.wait()


def _check_metadata(raw, known):
    from greenware.bundle.ids import canonical_json
    for key in ("_modules", "_external", *(k for k in ("_outside",) if k in raw)):
        names = raw[key]
        if (not isinstance(names, list) or len(names) > 4096
                or any(not isinstance(n, str) or len(n) > 1024 for n in names)):
            raise _invalid()
    observed = raw["_observed"]
    if (not isinstance(observed, dict) or not set(raw["_modules"]) <= known.keys()
            or not observed.keys() <= known.keys() or any(known[n] != h for n, h in observed.items())):
        raise _invalid()
    if not isinstance(raw["params"], dict) or len(canonical_json(raw["params"])) > 1 << 20:
        raise _invalid()
    if "_functions_s" in raw:
        value = raw["_functions_s"]
        if type(value) not in (int, float) or not 0 <= value <= TIMEOUT_S or not math.isfinite(value):
            raise _invalid()
    if "_declared" in raw:
        if not isinstance(raw["_declared"], dict) or len(canonical_json(raw["_declared"])) > 1 << 20:
            raise _invalid()
        _declarations(raw["_declared"], raw["params"])


def _declarations(table, values):
    """Recheck the author table before family warnings, extremes or serialization can consume it."""
    from greenware import declare
    from greenware.bundle.ids import canonical_json

    rows = table["params"]
    families = table.get("families", {})
    if (set(table) - {"params", "families"} or not isinstance(rows, dict)
            or rows.keys() != values.keys() or not isinstance(families, dict)):
        raise _invalid()
    members = {}
    for name, fam in families.items():
        if (not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,63}", name)
                or set(fam) - {"module", "digest", "values", "replaced"}
                or not isinstance(fam["module"], str) or not re.fullmatch("[a-f0-9]{64}", fam["digest"])
                or not isinstance(fam["values"], dict) or not isinstance(fam.get("replaced", {}), dict)):
            raise _invalid()
        for key, value in fam["values"].items():
            if key in members or canonical_json(value) != canonical_json(values[key]):
                raise _invalid()
            members[key] = ("family", name)
        for key, change in fam.get("replaced", {}).items():
            if (key in members or set(change) != {"family_default", "value"}
                    or canonical_json(change["value"]) != canonical_json(values[key])):
                raise _invalid()
            members[key] = ("left", name)
    for key, row in rows.items():
        kind, default, value = row["kind"], row["default"], row["value"]
        if canonical_json(value) != canonical_json(values[key]):
            raise _invalid()
        desc = row.get("describe")
        if kind in ("whole", "number"):
            checked = declare._ranged(kind, default, row["lowest"], row["highest"], row.get("step"),
                                      row.get("unit"), desc, row.get("suggest"))
        elif kind == "choice":
            checked = declare._choice(default, row["options"], desc)
        elif kind in ("toggle", "seed", "color"):
            checked = declare._single(kind, default, desc)
        elif kind == "plain":
            checked = declare.Declared("plain", default)
        else:
            raise _invalid()
        expected = {**checked.table(), "value": value}
        if key in members:
            field, name = members[key]
            expected[field] = name
        if checked.fault(value) or canonical_json(row) != canonical_json(expected):
            raise _invalid()


def decode(data, known):
    from greenware.record import received
    try:
        counts = _HEADER.unpack_from(data)
        size, length = counts
        if (size > RECORD_BYTES or length > LIMITS["binary_bytes"]
                or len(data) != _HEADER.size + size + length):
            raise _invalid()
        result = received.parse(data[_HEADER.size:_HEADER.size + size])
        if not isinstance(result, dict):
            raise _invalid()
        if set(result) == {"error"}:
            # Foreign advice is untrusted text. Never forward its suggested host command.
            error = result["error"]
            if not isinstance(error, dict) or not isinstance(error.get("message"), str):
                raise _invalid()
            reason = ascii(error["message"][:240])
            raise GreenwareError("PROGRAM_FAILED", f"The isolated program reported {reason}.",
                                 "Review its source and inputs before trying a different revision.")
        raw = result["ok"]
        if (set(result) != {"ok"} or not isinstance(raw, dict)
                or {"_binary", "_runtime"} & raw.keys()):
            raise _invalid()
        _check_metadata(raw, known)
        blob = data[_HEADER.size + size:]
        record = {k: v for k, v in raw.items() if k not in ("_declared", "_functions_s", "_modules",
                                                             "_external", "_observed", "_outside")}
        if raw["greenware"] == "scene-plan-1":
            from greenware.record.scene import ScenePlan
            if blob:
                raise _invalid()
            ScenePlan.model_validate(record)
        else:
            # The normal build assigns the source id only after observing all inputs.
            record["source"] = "0" * 64
            received.validate(json.dumps(record, allow_nan=False).encode("utf-8"), blob)
        if blob:
            raw["_binary"] = blob
        return raw
    except GreenwareError as exc:
        if exc.code in ("BAD_RECORD", "PROGRAM_FAILED"):
            raise
        raise _invalid() from None
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError, RecursionError,
            OSError, struct.error):
        raise _invalid() from None


def stage(root: Path, path: Path, params, dest: Path):
    from greenware.bundle.storage import relative_file
    from greenware.run.native import _sent

    entry = path.relative_to(root).as_posix()
    files = dest / "files"
    files.mkdir(parents=True)
    known = {}
    total = 0
    for member in root.rglob("*"):
        if member.is_symlink():
            raise _invalid()
        if member.is_dir():
            continue
        total += member.stat().st_size
        if not member.is_file() or total > INPUT_BYTES or len(known) >= INPUT_COUNT:
            raise _invalid()
        name = member.relative_to(root).as_posix()
        target = relative_file(files, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = member.read_bytes()
        target.write_bytes(data)
        if member.is_relative_to(path.parent):
            known[member.relative_to(path.parent).as_posix()] = hashlib.sha256(data).hexdigest()
    if path.name not in known:
        raise _invalid()
    request = {"entry": entry, "params": json.loads(_sent(params))}
    data = json.dumps(request).encode("utf-8")
    if len(data) > 1 << 20 or total + len(data) > INPUT_BYTES:
        raise _invalid()
    (dest / "request.json").write_bytes(data)
    # Rootless Docker maps the unprivileged user to a different uid. No other process
    # can traverse the private parent. Only the read-only child tree is mounted.
    if os.name != "nt":
        dest.chmod(0o755)
        for p in dest.rglob("*"):
            p.chmod(0o755 if p.is_dir() else 0o644)
    return known


def run_isolated(root, path, params, script, declared):
    lock = declared.get(path.name + ".lock", b"") if script.get("dependencies") else b""
    image = image_for(lock)
    with TemporaryDirectory(prefix="gw-isolated-") as directory:
        temp = Path(directory)
        config = temp / "client"
        config.mkdir()
        client = docker(config)
        inputs = temp / "inputs"
        known = stage(root, path, params, inputs)
        name = "greenware-" + uuid.uuid4().hex
        data = _invoke(client, arguments(name, inputs, image), name)
        raw = decode(data, known)
        # Only the parent can attest which image it started.
        raw["_runtime"] = {"mode": "docker-pinned", "image": image}
        return raw
