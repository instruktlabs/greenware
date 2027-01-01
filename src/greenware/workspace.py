"""Owner tools for a Greenware workspace. Never execute a project file during upkeep."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import tomllib

from pydantic import BaseModel

from greenware import __version__
from greenware.bundle.storage import path_lock
from greenware.errors import GreenwareError
from greenware.links import follows_link
from greenware.ops.init import HARNESSES, _greenware_source, _project_name, _pyproject, _relative_source, _templates
from greenware.ops.paths import shown
from greenware.ops.revisions import MARKER

_CONFIG = {
    "claude-code": ".mcp.json",
    "codex": ".codex/config.toml",
    "cursor": ".cursor/mcp.json",
    "opencode": "opencode.json",
    "copilot": ".vscode/mcp.json",
    "antigravity": ".agents/mcp_config.json",
}


class WorkspaceReport(BaseModel):
    workspace: str
    version: str
    harness: str | None
    legacy: bool
    missing: list[str]
    outdated: list[str]
    kept: list[str]
    changed: list[str]
    issues: list[str]
    ok: bool

    def text(self):
        lines = [f"{self.workspace}  {'ready' if self.ok else 'needs attention'}  Greenware {self.version}"]
        for label in ("changed", "missing", "outdated", "kept", "issues"):
            lines.extend(f"{label:10} {item}" for item in getattr(self, label))
        if self.missing:
            lines.append("Use --action repair to restore missing setup files.")
        if self.legacy or self.outdated:
            lines.append("Use --action upgrade to refresh unchanged templates and remember the installed version.")
        if self.issues:
            lines.append("Review those entries yourself. No edited file was replaced.")
        return "\n".join(lines)


def _invalid(note):
    return GreenwareError("BAD_WORKSPACE", note,
                          "Choose the root of an initialized workspace. Restore damaged settings from a known copy.")


def _read(path: Path):
    if follows_link(path) or path.is_symlink():
        raise _invalid(f"{path.name} follows a link. Use plain workspace folders and files.")
    if not os.path.lexists(path):
        return None
    if not path.is_file() or path.stat().st_size > 4 << 20:
        raise _invalid(f"Expected a setup file no larger than 4 MiB at {path.name}.")
    with path.open("rb") as stream:
        data = stream.read((4 << 20) + 1)
    if len(data) > 4 << 20:
        raise _invalid(f"{path.name} changed while reading it.")
    return data


def _descriptor(data):
    if data is None:
        raise _invalid("This folder has no .greenware/workspace.json.")
    try:
        row = json.loads(data)
    except (ValueError, RecursionError):
        raise _invalid("Cannot read workspace settings as JSON.") from None
    if (not isinstance(row, dict) or row.get("greenware") != "workspace-1"
            or not isinstance(row.get("name"), str) or not row["name"]):
        raise _invalid("Unrecognized workspace settings.")
    _project_name(row["name"], "")
    if "targets" in row:
        from greenware.ops.targets import checked

        if not isinstance(row["targets"], list):
            raise _invalid("Expected a list of targets.")
        checked(row["targets"])
    if "helpers" in row:
        helpers = row["helpers"]
        if (not isinstance(helpers, list)
                or any(not isinstance(h, str) or not h or "\\" in h or h.startswith("/")
                       or ".." in Path(h).parts for h in helpers)):
            raise _invalid("Expected helpers to be a list of relative workspace folder paths.")
    if "setup" in row:
        setup = row["setup"]
        if (not isinstance(setup, dict) or setup.get("harness") not in (None, *HARNESSES)
                or not isinstance(setup.get("version"), str) or type(setup.get("skills")) is not bool
                or not isinstance(setup.get("files"), dict)
                or not all(isinstance(v, str) and len(v) == 64 for v in setup["files"].values())):
            raise _invalid("The workspace setup record is incomplete.")
    return row


def workspace_helpers(program: Path) -> list[Path]:
    """Resolved shared helper directories declared for `program`'s workspace (plus `<bundle>/_helpers` when present)."""
    from greenware.ops.revisions import workspace_of

    prog_dir = program.resolve().parent
    out: list[Path] = []
    seen: set[Path] = set()

    def add(folder: Path) -> None:
        try:
            res = folder.resolve()
        except OSError:
            return
        if res.is_dir() and res != prog_dir and res not in seen:
            seen.add(res)
            out.append(res)

    bundled = prog_dir / "_helpers"
    if bundled.is_dir():
        add(bundled)
    ws = workspace_of(program)
    if ws is not None:
        ws_root = ws.resolve()
        try:
            row = _descriptor(_read(ws_root / MARKER))
        except GreenwareError:
            return out
        for rel in row.get("helpers", ()):
            cand = (ws_root / rel).resolve()
            if cand.is_relative_to(ws_root):
                add(cand)
    return out


def _config(data, harness):
    item = tomllib.loads(data.decode()) if harness == "codex" else json.loads(data)
    key = {"codex": "mcp_servers", "opencode": "mcp", "copilot": "servers"}.get(harness, "mcpServers")
    servers = item[key]
    if harness == "opencode" and "servers" in servers:
        servers = servers["servers"]
    return item, servers["greenware"]


def _launcher(current, expected, harness):
    """Distinguish a moved stock launcher from extra servers or owner settings."""
    try:
        config, have = _config(current, harness)
        _, want = _config(expected, harness)
        legacy = harness == "opencode" and "servers" not in config["mcp"]
        if harness == "opencode" and (have.get("disabled", False) is not False
                                      or have.get("type") != "local" or ("enabled" in have and not legacy)):
            return "custom"
        if harness == "opencode" and not legacy and (have.get("protocol") != want["protocol"]
                                                      or have.get("codemode") is not want["codemode"]):
            return "tool settings"
        fields = ["command"] if harness == "opencode" else ["command", "args"]
        if not legacy and all(have.get(k) == want[k] for k in fields) and have.get("enabled", True):
            return "current"
        if harness == "opencode":
            command, *args = have["command"]
        else:
            command, args = have["command"], have["args"]
        if (not isinstance(command, str) or not isinstance(args, list) or len(args) != 5
                or args[:-1] != ["-m", "greenware", "mcp", "--workspace"] or not isinstance(args[-1], str)):
            return "custom"
        # Only the previous workspace root may differ. Parsing alone would
        # discard TOML comments, formatting and an owner's interpreter choice.
        old = Path(args[-1])
        if not old.is_absolute():
            return "custom"
        original, _ = _templates(old, harness, False, protect=False)
        template = original[_CONFIG[harness]]
        if legacy:
            # Recreate the complete v1 template, including whitespace, before
            # offering an in-place upgrade to a project without a setup record.
            v1, server = _config(template.encode(), harness)
            v1["mcp"] = {"greenware": {"type": "local", "command": server["command"], "enabled": True}}
            template = json.dumps(v1, indent=2) + "\n"
        return "generated" if template.encode() == current else "custom"
    except (AttributeError, TypeError, ValueError, KeyError):
        return "custom"


def _apply(root, changes):
    """Stage complete bytes first. Publish the descriptor last and undo only our own writes."""
    with TemporaryDirectory(prefix="setup-", dir=root / ".greenware") as tmp:
        prepared = []
        for index, (name, before, after) in enumerate(changes):
            target = root / name
            new, backup = Path(tmp) / f"{index}.new", Path(tmp) / f"{index}.old"
            new.write_bytes(after)
            if before is not None:
                backup.write_bytes(before)
            prepared.append((target, before, after, new, backup))
        done, created = [], []
        try:
            for target, before, after, new, backup in prepared:
                if _read(target) != before:
                    raise _invalid(f"{target.name} changed while upgrading the workspace. Retry.")
                for parent in reversed(target.relative_to(root).parents):
                    if not (folder := root / parent).exists():
                        folder.mkdir()
                        created.append(folder)
                if before is None:
                    os.link(new, target)
                else:
                    os.replace(new, target)
                done.append((target, backup, after))
        except BaseException:
            for target, backup, after in reversed(done):
                if _read(target) == after:
                    if backup.exists():
                        os.replace(backup, target)
                    else:
                        target.unlink()
            for folder in reversed(created):
                if not any(folder.iterdir()):
                    folder.rmdir()
            raise


def _project_issue(root, current, dependency, local, generated):
    """Do not silently replace a workspace's local source with an index requirement."""
    if local is not None and not local.exists():
        return "The installed Greenware wheel or checkout is missing. Restore it before upgrading."
    if local is None and dependency != f"greenware=={__version__}":
        return "Cannot identify the installed Greenware release. Check the active Python environment."
    if current is None or (generated and local is not None):
        return None
    try:
        config = tomllib.loads(current.decode())
        source = config.get("tool", {}).get("uv", {}).get("sources", {}).get("greenware")
        if source is not None:
            if not source.get("path") or not (root / source["path"]).exists():
                return "Check the local Greenware source in pyproject.toml before syncing."
            if local is None:
                return "This project uses a local Greenware source. Run workspace with that installation."
        elif not generated:
            deps = config.get("project", {}).get("dependencies", [])
            if not isinstance(deps, list) or not any(
                re.fullmatch(r"greenware(?:\[[^]]+\])?==" + re.escape(__version__), dep, re.I) for dep in deps
            ):
                return "Check the Greenware dependency in pyproject.toml against the installed version."
    except (TypeError, AttributeError, ValueError, OSError):
        return "Repair pyproject.toml with the original project settings."
    return None


def _inspect(root, action, harness):
    raw = _read(root / MARKER)
    marker = _descriptor(raw)
    setup = marker.get("setup", {})
    choices = [k for k, f in _CONFIG.items() if os.path.lexists(root / f)]
    selected = harness or setup.get("harness")
    if selected is None and not setup and choices:
        if len(choices) != 1:
            raise GreenwareError("BAD_WORKSPACE", "This workspace has several harness files.",
                                 "Choose which to check with --harness and one of " + ", ".join(choices))
        selected = choices[0]
    if selected not in (None, *HARNESSES) or (setup.get("harness") and selected != setup["harness"]):
        raise GreenwareError("BAD_ARGUMENT", "Choose the workspace's configured harness.",
                             "Omit --harness or use the name recorded at initialization.")
    skills = setup.get("skills", (root / ".agents/skills").is_dir())
    extra, _ = _templates(root, selected, skills, protect=False)
    dependency, local = _greenware_source()
    project = _pyproject(marker["name"], dependency, _relative_source(root, local) if local else None,
                         local.is_dir() if local else None, targets=marker.get("targets"))
    templates = {"pyproject.toml": project, "programs/.gitkeep": "", "out/.gitignore": "*\n!.gitignore\n", **extra}
    missing, outdated, kept, issues, changes = [], [], [], [], []
    if skills:
        # Initialization can intentionally leave an owner's AGENTS.md alone
        # and omit the Claude pointer that would import it.
        if setup:
            for guide in ("AGENTS.md", "CLAUDE.md"):
                if guide in templates and guide not in setup["files"]:
                    templates.pop(guide)
                    kept.append(guide)
        elif ("CLAUDE.md" in templates and not os.path.lexists(root / "CLAUDE.md")
              and _read(root / "AGENTS.md") not in (None, templates["AGENTS.md"].encode())):
            templates.pop("CLAUDE.md")
    tracked = {}
    for name, text in templates.items():
        desired = text.encode("utf-8")
        current = _read(root / name)
        digest = sha256(desired).hexdigest()
        previous = setup.get("files", {}).get(name)
        generated = current is not None and sha256(current).hexdigest() == previous
        if name == "pyproject.toml" and (issue := _project_issue(root, current, dependency, local, generated)):
            issues.append(issue)
            if current is None:
                missing.append(name)
            else:
                kept.append(name)
            if previous:
                tracked[name] = previous
            continue
        if current == desired:
            tracked[name] = digest
            continue
        if current is None:
            if action == "check":
                missing.append(name)
                continue
        else:
            if not generated and name == _CONFIG.get(selected):
                state = _launcher(current, desired, selected)
                generated = state == "generated" and not setup
                if state == "tool settings":
                    issues.append(f"Review mcp.servers.greenware in {name}. Use this Python and workspace, "
                                  'protocol "legacy" and codemode false to expose tools directly.')
                elif state != "current" and not generated:
                    issues.append(f"Update the Greenware launcher in {name} to use this Python and workspace.")
            if not generated:
                kept.append(name)
                if previous:
                    tracked[name] = previous
                continue
            if action != "upgrade":
                outdated.append(name)
                if previous:
                    tracked[name] = previous
                continue
        changes.append((name, current, desired))
        tracked[name] = digest

    legacy = not setup or setup["version"] != __version__
    changed = [name for name, _, _ in changes]
    if action == "upgrade" or (action == "repair" and changes and setup):
        version = __version__ if action == "upgrade" else setup["version"]
        revised = {"version": version, "harness": selected, "skills": skills, "files": tracked}
        if setup != revised:
            marker["setup"] = revised
            changes.append((MARKER.as_posix(), raw, (json.dumps(marker, indent=2) + "\n").encode("utf-8")))
        legacy = version != __version__
    if changes:
        _apply(root, changes)
    return WorkspaceReport(workspace=shown(root), version=__version__, harness=selected, legacy=legacy,
                           missing=missing, outdated=outdated, kept=kept, changed=changed, issues=issues,
                           ok=not (missing or outdated or legacy or issues))


def maintain(*, path: str = ".", action: str = "check", harness: str | None = None,
             probe: bool = False) -> WorkspaceReport:
    """Check an initialized workspace. Only repair or upgrade writes files.

    Args:
        path: the workspace root.
        probe: also test the private local build record with a temporary file and lock. No source is approved.
        action: check, repair missing files, or upgrade unchanged setup files and restore missing ones.
        harness: the original harness name, if an older workspace has no unambiguous launcher.
    """
    from greenware.ops.library import _path
    if action not in ("check", "repair", "upgrade"):
        raise GreenwareError("BAD_ARGUMENT", f"Unknown action {action!r}.",
                             "Use --action check, --action repair or --action upgrade.")
    try:
        root = _path(path)
        if probe and action != "check":
            raise GreenwareError("BAD_ARGUMENT", "Probe is a check only.", "Use --probe without --action.")
        if action == "check":
            report = _inspect(root, action, harness)
            if probe:
                from greenware.ops.trust import probe_record
                if issue := probe_record():
                    report.issues.append(issue)
                    report.ok = False
            return report
        _descriptor(_read(root / MARKER))
        with path_lock(root / MARKER, "workspace"):
            return _inspect(root, action, harness)
    except (OSError, ValueError, RecursionError, RuntimeError):
        raise _invalid("Cannot finish workspace maintenance. Check folder access and available space.") from None

class Stamped(BaseModel):
    bundle: str
    receipt: str
    created: str
    version: str
    implementation: str
    fingerprint: str
    bundle_generation: str
    runtime: bool

    def text(self):
        return (f"{self.bundle}/  {'game' if self.runtime else 'author'} copy\n"
                f"{self.receipt}  Greenware {self.version}  {self.created}\n"
                f"fingerprint  {self.fingerprint}")


def stamp(*, bundle: str, out: str, runtime: bool = False) -> Stamped:
    """Copy one checked asset or scene into a fresh folder with a dated file inventory.

    Args:
        bundle: the full asset or scene bundle.
        out: an unused folder that will hold bundle/ and stamp.json.
        runtime: leave out author programs and parts records for a game.
    """
    from greenware.bundle.storage import relative_file
    from greenware.ops.export import _export
    from greenware.ops.library import _apart, _new, _path, _writing
    from greenware.run.recipe import _compiler_digest, recipe_matches

    builders = {}

    def identify(found):
        for asset in (found.opened.assets if hasattr(found, "opened") else [found]):
            if not (recipe := asset.sidecar.get("recipe")):
                continue
            try:
                data = json.loads(relative_file(asset.path, recipe).read_bytes())
                side = asset.sidecar
                if not recipe_matches(data, entry=asset.asset + ".gw.py", source=side["source"],
                                      merge=side.get("merge", "material")):
                    raise ValueError
                info = data["toolchain"]
                if (not isinstance(info["greenware"], str) or not info["greenware"].strip()
                        or not re.fullmatch("[0-9a-f]{64}", info["implementation"])):
                    raise ValueError
                builders[side["source"]] = {k: info[k] for k in ("greenware", "implementation")}
            except (TypeError, KeyError, ValueError, RecursionError):
                raise GreenwareError("BAD_BUNDLE", "Cannot identify the build recipe.",
                                     "Check the original bundle and rebuild from the saved program.") from None

    with _writing():
        dest = _path(out)
        _apart(dest, _path(bundle))
        with _new(dest) as stage:
            target = stage / "bundle"
            copied = _export(str(target), bundle=bundle, runtime=runtime, identify=identify)
            hashes = {}
            for path in sorted(target.rglob("*")):
                if path.is_file():
                    with path.open("rb") as stream:
                        hashes[path.relative_to(target).as_posix()] = file_digest(stream, "sha256").hexdigest()
            answer = Stamped(bundle=shown(dest / "bundle"), receipt=shown(dest / "stamp.json"),
                             created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             version=__version__, implementation=_compiler_digest(),
                             fingerprint=copied.fingerprint, bundle_generation=copied.bundle_generation,
                             runtime=runtime)
            receipt = {"greenware": "stamp-1", "asset": copied.asset, "source": copied.source,
                       "output_id": copied.output_id, "built_with": builders,
                       **answer.model_dump(exclude={"receipt", "bundle"}), "files": hashes}
            (stage / "stamp.json").write_bytes((json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode())
    return answer
