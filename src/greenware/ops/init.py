"""`init`: make a workspace (a uv project with programs/, out/ and .greenware/) and wire it into a harness."""
from __future__ import annotations

import errno
import os
import shlex
import stat
from contextlib import ExitStack
from pathlib import Path

from pydantic import BaseModel, Field

from greenware.errors import GreenwareError
from greenware.ops.table import operation

HARNESSES = ("claude-code", "codex", "cursor", "opencode", "copilot", "antigravity")

# The guide an agent finds when it arrives in a workspace. Every harness init wires reads AGENTS.md at the
# workspace's root; Claude Code reads CLAUDE.md instead when one is there, so it gets a CLAUDE.md that imports it.
GUIDE = "AGENTS.md"
CARD = "GRAMMAR.md"  # the grammar card, beside the skills
POINTERS = {"claude-code": ("CLAUDE.md", "@AGENTS.md\n")}


class NotWritten(BaseModel):
    file: str = Field(description="the file init left as it was, relative to the workspace")
    why: str = Field(description="why init did not write it, and what to do instead")


class InitResult(BaseModel):
    workspace: str
    name: str
    harness: str | None = None
    files: list[str] = Field(description="what init wrote, relative to the workspace")
    greenware: str = Field(description="the workspace's greenware: a version from the index, or 'local' for "
                                       "a checkout or wheel")
    greenware_source: str | None = Field(default=None, exclude_if=lambda value: value is None,
                                        description="the local Greenware path written to pyproject.toml")
    greenware_editable: bool | None = Field(default=None, exclude_if=lambda value: value is None,
                                           description="whether the local Greenware source is editable")
    targets: list[str] = Field(default_factory=list, description="what the workspace's assets are for")
    engine_paths: dict[str, str] = Field(default_factory=dict, description="local installations found at init")
    targets_chosen: bool = Field(default=False, description="whether the owner named the targets; otherwise they "
                                                            "are the default")
    not_written: list[NotWritten] = Field(
        default_factory=list, exclude_if=lambda value: not value,
        description="guide files init did not write because a file was already there; that file is left as it was")

    def text(self) -> str:
        from greenware.ops.targets import CHANGE

        aimed = f"{'targets':<10} {', '.join(self.targets) or 'none'}"
        aimed += "" if self.targets_chosen else f"   (the default; to change them: {CHANGE})"
        lines = [f"{'workspace':<10} {self.workspace}/   ({self.name}, greenware {self.greenware})", aimed]
        lines += [f"{'found':<10} {name}   {where}" for name, where in self.engine_paths.items()]
        if not self.engine_paths:
            lines.append("found      no engines in the usual locations")
        lines += [f"{'wrote':<10} {f}" for f in self.files]
        if self.greenware_source is not None:
            kind = "editable" if self.greenware_editable else "wheel"
            lines.append(f"Greenware source ({kind}): {self.greenware_source} in pyproject.toml")
        lines += [f"{'not written':<10} {n.file}: {n.why}" for n in self.not_written]
        if self.harness:
            lines.append(f"{'harness':<10} {self.harness}: the greenware MCP server is configured")
        if any(f.endswith("/SKILL.md") for f in self.files):
            lines.append(f"{'skills':<10} author, refine, check and remix skills installed, plus rigging, retopology and characters")
        if GUIDE in self.files:
            lines.append(f"{'guide':<10} {GUIDE}: what this folder is and how to work in it")
        import re
        if re.fullmatch(r"[a-zA-Z0-9_.:/ -]+", self.workspace):
            path = f' --path "{self.workspace}"'
        else:
            lines.append("Run these checks from inside the new workspace.")
            path = ""
        lines.append(f"check      greenware workspace{path} --probe")
        lines.append(f"discover   greenware discover --capabilities{path}")
        lines.append(f"{'next':<10} write programs/<name>.gw.py, then build it")
        return "\n".join(lines)


def guide_text(skill_roots: list[str], skills: list[tuple[str, str]], python: str) -> str:
    """The workspace guide: what the folder is, the check that its Greenware answers, the loop, the skills, and the
    two routes. It names only operations that are built and paths a fresh workspace holds."""
    roots = " and ".join(f"`{r}/`" for r in skill_roots)
    fallback = "-m greenware discover --capabilities"
    powershell_python = python.replace("'", "''")
    lines = [
        "# A Greenware workspace",
        "",
        "Author assets here as Python programs. Paths are relative to this workspace.",
        "Greenware is [open source](https://github.com/instruktlabs/greenware). "
        "See [CONTRIBUTING.md](https://github.com/instruktlabs/greenware/blob/main/CONTRIBUTING.md) "
        "to modify Greenware or [search issues](https://github.com/instruktlabs/greenware/issues). "
        "Ask the user before posting.",
        "- `programs/` holds the programs, one `<asset>.gw.py` for each asset.",
        "- `out/` holds one bundle per asset in `out/<asset>/`.",
        "- `.greenware/` holds the revisions used by `edit`. Leave those revisions intact.",
        "",
        "## Check the workspace",
        "Call the Greenware MCP tool `discover` with `capabilities` set to true or run the command below.",
        "```sh",
        "greenware discover --capabilities",
        "```",
        "",
        "If `greenware` is not on the PATH here, use the command for your shell:",
        f"- Bash: `{shlex.quote(python)} {fallback}`",
        f"- PowerShell: `& '{powershell_python}' {fallback}`",
        "",
        "Check that `workspace` gives this folder as `root`. If MCP points elsewhere or fails, tell the user",
        "and use the command line here. Stop if no shell is available. The answer also gives limits and timeouts.",
        "",
        "## Start from an example",
        "Greenware comes with editable examples. Look there first for a starting point. Plain words work:",
        "```sh",
        "greenware examples lion",
        "greenware examples --copy example:gallery/lion --out programs",
        "```",
        "Over MCP, `discover(kind=\"example\", query=\"lion\")`. They are a frame of reference, not a quality bar.",
        "",
        *_targets_lines(),
        f"The grammar card, `{skill_roots[0]}/{CARD}`, or `discover` with no arguments, is one page with the frame, a",
        "program, and every signature. For one entry, try `discover(query=\"attachment point\")`, then",
        "`discover(ids=[\"api:attach\"])`. Start with these public contracts. If skill files",
        "cannot be read, ask for `discover(ids=[\"guide:program-contract\", \"guide:review-and-measures\"])`.",
        "",
        "## The loop",
        "Report triangles and draw calls. Leave limits unset unless supplied. Preserve owner budgets.",
        "If over budget, report the cost and ask before changing limits or making them warnings.",
        "In `programs/<asset>.gw.py` start with `material=\"frame\"` on a part. Add `asset.material(...)` later.",
        "Run `build` for sheets and stage times. Try `greenware picture --bundle out/<asset> --clay`.",
        "Check shape and joins from several angles. Use `picture` for close-ups and replay the cameras in colour.",
        "Use `sheet` on the CLI for far levels and `measure` for sizes and gaps. Before delivery, `check` rebuilds",
        "and compares. Use `matrix` to verify imports in the target engines.",
        "",
        "Edit from the intended bundle's source ID. Read UTF-8 and refresh outdated pictures. "
        "For `UNTRUSTED_PROGRAM`, review the source with the owner before allowing execution.",
        "For missing or wrong `next:` or conflicting views, log steps in `notes.md` in `.greenware/` and tell the user.",
        "",
        "## Skills",
        f"The skills are in {roots}. Open the one for the job:",
        *[f"- `{name}`: {use}" for name, use in skills],
        "",
        "## The command line and MCP",
        "MCP lists the operations for these targets. `greenware --help` lists all of them with the same names",
        "and arguments. Search with `greenware discover --query hinge`.",
        "",
    ]
    return "\n".join(lines)


def _targets_lines() -> list[str]:
    """What holds whenever the owner chooses: the answer, and never this file, says whether they have."""
    from greenware.ops.targets import CHANGE, DECLARED_TARGETS

    return ["External readers are optional. Build and preview assets with Greenware alone.",
            f"If an import check is needed, ask which target to use: {', '.join(DECLARED_TARGETS)}. The owner sets them with",
            f"`{CHANGE}`.", "",
            "`targets.runnable` lists local readers. By default, `matrix` checks declared GLB readers only.",
            "In Studio use `greenware roblox --bundle out/<asset> --editable --run` for a local model.",
            "After reopening, run `require(m.Greenware).restore(m)` on model m. Ask for Studio mesh views",
            "with `matrix` and `--engines roblox`. For static s&box ModelDoc export see the check skill.", ""]


SKILL_USES = {
    "greenware-author-asset": "a new asset from a brief.",
    "greenware-refine-asset": "changes to an asset already built.",
    "greenware-check-asset": "the checks before an asset is delivered.",
    "greenware-rig-animate": "pivots, weights, contacts, animation and motion checks.",
    "greenware-retopologize": "replacement loops, attribute transfer and pose-aware reduction.",
    "greenware-humanoid": "clothed characters, their rig, outfits and motion.",
    "greenware-remix-asset": "a new asset or scene from a packaged example or a reviewed revision in a private collection.",
}


def _claude_guide_advice(root: Path) -> str:
    if (root / "CLAUDE.md").is_dir():
        return (" Move or rename the directory named CLAUDE.md before creating a CLAUDE.md file with the line "
                "@AGENTS.md so Claude Code can read the guide.")
    if os.path.lexists(root / "CLAUDE.md"):
        return " Add the line @AGENTS.md to your CLAUDE.md file so Claude Code can read the guide."
    return " Create a CLAUDE.md file with the line @AGENTS.md so Claude Code can read the guide."


def _guide_recovery(root: Path, harness: str | None) -> str:
    command = "greenware init --path greenware-guide-example --skills"
    if harness:
        command += f" --harness {harness}"
    if (root / GUIDE).is_dir():
        destination = (f"Move or rename the directory named {GUIDE}, then copy the example's {GUIDE} file "
                       f"to {GUIDE} in this workspace.")
    else:
        destination = f"Copy the example's {GUIDE} text into your {GUIDE} file."
    claude = _claude_guide_advice(root) if harness == "claude-code" else ""
    return (f"{GUIDE} was already here, and init never overwrites an existing entry. To add the guide, init an "
            f"empty folder with `{command}` from this workspace. {destination}{claude}")


def _greenware_source() -> tuple[str, Path | None]:
    """Retain local sources and pin index installs to the running release."""
    import json
    from importlib import metadata
    from urllib.parse import urlsplit
    from urllib.request import url2pathname

    from greenware import __version__

    try:
        direct = metadata.distribution("greenware").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        direct = None
    if direct:
        url = urlsplit(json.loads(direct).get("url", ""))
        if url.scheme == "file":
            path = f"//{url.netloc}{url.path}" if url.netloc and url.netloc != "localhost" else url.path
            return "greenware", Path(url2pathname(path))
    return f"greenware=={__version__}", None


def _project_name(name: str | None, folder: str) -> str:
    from importlib.resources import files
    import re

    project = name
    if not project:
        derived = re.sub(r"[^A-Za-z0-9_-]+", "-", folder).lstrip("-_")
        project = derived[:64].rstrip("-_") or "greenware-assets"
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9])?", project):
        raise GreenwareError("BAD_NAME", f"{project!r} cannot name a project",
                             "use at most 64 letters, digits, dots, dashes or underscores, "
                             "starting and ending with a letter or digit")
    canonical = re.sub(r"[-_.]+", "-", project).lower()
    reserved = files("greenware.ops").joinpath("workspace_dependency_names.txt").read_text(encoding="utf-8")
    if canonical in reserved.splitlines():
        if not name:
            return f"{canonical}-assets"
        raise GreenwareError("BAD_NAME", f"{project!r} shadows a package required by Greenware",
                             f"choose a different project name, such as {canonical}-assets")
    return project


def _relative_source(root: Path, source: Path) -> str:
    if root.anchor.casefold() == source.anchor.casefold():
        return Path(os.path.relpath(source, root)).as_posix()
    return source.as_posix()


def _pyproject(name: str, dependency: str, local: str | None, editable: bool | None, *,
               targets: list[str] | None = None) -> str:
    import json

    # The implicit default keeps the base install. Request the optional browser
    # driver when the owner explicitly selects three.js. Preserve any version pin.
    if targets and "three" in targets:
        dependency = dependency.replace("greenware", "greenware[three]", 1)
    lines = [
        "[project]",
        f'name = "{name}"',
        'version = "0.1.0"',
        'description = "Greenware assets"',
        'requires-python = ">=3.11"',
        f'dependencies = ["{dependency}"]',
        "",
        "[tool.uv]",
        "package = false",
        "",
    ]
    if local is not None:
        settings = f"path = {json.dumps(local, ensure_ascii=False)}"
        if editable:
            settings += ", editable = true"
        lines += ["[tool.uv.sources]", f"greenware = {{ {settings} }}", ""]
    return "\n".join(lines)


def _missing_directories(path: Path) -> list[Path]:
    """Missing ancestors, parent first. An existing nondirectory or dangling link blocks creation."""
    missing = []
    for directory in (path, *path.parents):
        if directory.is_dir():
            break
        if os.path.lexists(directory):
            raise GreenwareError("WORKSPACE_EXISTS", f"{directory.name} is not a usable directory",
                                 "choose a workspace folder with a clear directory path")
        missing.append(directory)
    return missing[::-1]


def _undo_created(path: Path, original: os.stat_result, leftovers: list[Path]) -> None:
    """Preserve replaced entries and directories to which someone else added files."""
    try:
        if not os.path.samestat(path.lstat(), original):
            return
        if stat.S_ISDIR(original.st_mode):
            path.rmdir()
        else:
            path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            leftovers.append(path)


def _report_leftovers(root: Path, leftovers: list[Path]) -> None:
    if leftovers:
        names = sorted(Path(os.path.relpath(path, root)).as_posix() for path in leftovers)
        raise GreenwareError("WORKSPACE_WRITE_FAILED",
                             f"initialization failed and cleanup could not remove {', '.join(names)}",
                             "close files in use, check folder access, and inspect the listed paths "
                             "before moving any generated leftovers aside to retry")


def _write_workspace(root: Path, root_dirs: list[Path], files: dict[str, str]) -> None:
    marker = root / ".greenware"
    if os.path.lexists(marker):
        raise GreenwareError("WORKSPACE_EXISTS", f"{root.name} is a workspace already",
                             "init a new folder, or work in this one")
    conflicts = [name for name in files if os.path.lexists(root / name)]
    if conflicts:
        raise GreenwareError("WORKSPACE_EXISTS", f"{root.name} already holds {', '.join(conflicts)}",
                             "init a new folder; init never overwrites a file")

    parents: set[Path] = set()
    for name in files:
        cur = Path(name).parent
        while cur not in (Path("."), Path("")):
            if cur != Path(".greenware"):
                parents.add(cur)
            cur = cur.parent
    for parent in sorted(parents, key=lambda p: (len(p.parts), p.as_posix())):
        directory = root / parent
        if os.path.lexists(directory) and not directory.is_dir():
            raise GreenwareError("WORKSPACE_EXISTS", f"{parent} is not a usable directory",
                                 "choose a folder with clear paths for the workspace directories")

    with ExitStack() as rollback:
        leftovers: list[Path] = []
        rollback.callback(_report_leftovers, root, leftovers)  # runs after every removal attempt

        def mkdir(directory: Path, *, reuse: bool) -> None:
            try:
                directory.mkdir()
            except FileExistsError:
                if reuse and directory.is_dir():
                    return
                raise
            rollback.callback(_undo_created, directory, directory.lstat(), leftovers)

        for directory in root_dirs:
            mkdir(directory, reuse=True)
        # Only the initializer that creates the marker can write workspace files.
        mkdir(marker, reuse=False)
        for parent in sorted(parents, key=lambda p: (len(p.parts), p.as_posix())):
            mkdir(root / parent, reuse=True)
        for name, text in files.items():
            target = root / name
            try:
                stream = open(target, "x", encoding="utf-8", newline="\n")
            except PermissionError:
                # On Windows a competing directory can make exclusive file creation report access denied.
                if target.is_dir():
                    raise FileExistsError(errno.EEXIST, "a directory occupies this path", str(target)) from None
                raise
            with stream as f:
                rollback.callback(_undo_created, target, os.fstat(f.fileno()), leftovers)
                f.write(text)
        rollback.pop_all()


def _templates(root: Path, harness: str | None, install_skills: bool, *, protect: bool):
    """Use exactly the same launcher and guides for initialization and maintenance."""
    import json
    import sys

    from greenware.guide import skill_files, skill_names
    from greenware.guide.card import card_text

    files = {}
    server = {"type": "stdio", "command": sys.executable,
              "args": ["-m", "greenware", "mcp", "--workspace", str(root)], "env": {}}
    if harness == "claude-code":
        files[".mcp.json"] = json.dumps({"mcpServers": {"greenware": server}}, indent=2) + "\n"
    elif harness == "cursor":
        files[".cursor/mcp.json"] = json.dumps({"mcpServers": {"greenware": server}}, indent=2) + "\n"
    elif harness == "codex":
        args_toml = ", ".join(json.dumps(a) for a in server["args"])
        files[".codex/config.toml"] = (
            "[mcp_servers.greenware]\n"
            f"command = {json.dumps(server['command'])}\n"
            f"args = [{args_toml}]\n"
        )
    elif harness == "opencode":
        files["opencode.json"] = json.dumps({
            "$schema": "https://opencode.ai/config.json",
            "mcp": {
                "servers": {
                    "greenware": {
                        "type": "local",
                        "command": [server["command"], *server["args"]],
                        "protocol": "legacy",
                        "codemode": False,
                    },
                },
            },
        }, indent=2) + "\n"
    elif harness == "antigravity":
        files[".agents/mcp_config.json"] = json.dumps({"mcpServers": {"greenware": server}}, indent=2) + "\n"
    elif harness == "copilot":
        files[".vscode/mcp.json"] = json.dumps({
            "servers": {
                "greenware": {
                    "type": "stdio",
                    "command": server["command"],
                    "args": server["args"],
                },
            },
        }, indent=2) + "\n"
    not_written: list[NotWritten] = []
    if install_skills:
        roots = [".agents/skills"]
        if harness == "claude-code":
            roots.append(".claude/skills")
        elif harness == "copilot":
            roots.append(".github/skills")
        # The guide goes with the skills: it sends the agent to them. A file already there stays as it is.
        uses = [(s, SKILL_USES.get(s, "see its SKILL.md.")) for s in skill_names()]
        pointer = POINTERS.get(harness or "")
        if protect and os.path.lexists(root / GUIDE):
            not_written.append(NotWritten(file=GUIDE, why=_guide_recovery(root, harness)))
            if pointer and not os.path.lexists(root / pointer[0]):
                not_written.append(NotWritten(
                    file=pointer[0], why=f"it would only import {GUIDE}, which is not the workspace guide here"))
        else:
            files[GUIDE] = guide_text(roots, uses, Path(sys.executable).as_posix())
        if pointer and GUIDE in files:
            if protect and os.path.lexists(root / pointer[0]):
                not_written.append(NotWritten(file=pointer[0], why=(
                    f"{pointer[0]} was already here, and init never overwrites an existing entry."
                    f"{_claude_guide_advice(root)}")))
            else:
                files[pointer[0]] = pointer[1]
        for base in roots:
            files[f"{base}/{CARD}"] = card_text()
            for sname in skill_names():
                for rel, content in skill_files(sname).items():
                    files[f"{base}/{sname}/{rel}"] = content
    return files, not_written


def _setup(harness, skills, files):
    from hashlib import sha256
    from greenware import __version__
    return {"version": __version__, "harness": harness, "skills": skills,
            "files": {name: sha256(text.encode("utf-8")).hexdigest() for name, text in files.items()
                      if name != ".greenware/workspace.json"}}


@operation("init", mcp=False)  # the owner runs it, from the command line or the SDK
def init(path: str = ".", harness: str | None = None, name: str | None = None,
         skills: bool | None = None, targets: list[str] | None = None) -> InitResult:
    """Create a project with programs/, out/ and .greenware/.

    For CLI or Python SDK use, run greenware init --path studio --skills.
    For MCP, use --harness with your client name instead. This also installs the skills.
    You can still use the CLI in an MCP project without starting the server.
    With the skills it writes AGENTS.md, a short guide for the agent that arrives in the folder (and, for Claude
    Code, a CLAUDE.md that imports it). Never overwrites anything: a guide file already there is left as it is,
    and the answer's not_written says why.

    Args:
        path: the workspace folder; made if missing, and it must not hold a workspace already.
        harness: the agent harness to wire in: claude-code, codex, cursor, opencode, copilot, or antigravity.
        name: the project's name; the folder's name if not given.
        skills: install packaged Agent Skills (defaults to true when harness is given, false otherwise).
        targets: what the assets are for: three, blender, unreal, unity, godot, roblox, sbox (none if left out). `greenware targets` changes them later.
    """
    import json

    from greenware.matrix.locations import inventory
    from greenware.ops import targets as aims
    from greenware.ops.paths import shown

    if harness is not None and harness not in HARNESSES:
        raise GreenwareError("UNKNOWN_HARNESS", f"no harness named {harness}",
                             f"use one of: {', '.join(HARNESSES)}")
    names = aims.checked(targets) if targets is not None else aims.DEFAULT
    install_skills = (harness is not None) if skills is None else bool(skills)
    try:
        # Check the supplied path before resolving it so a dangling link counts as a collision.
        requested = Path(path).expanduser().absolute()
        root_dirs = _missing_directories(requested)
        root = requested.resolve()
        if requested != root:
            root_dirs = _missing_directories(root)
        project = _project_name(name, root.name)
        dependency, local = _greenware_source()
        source = _relative_source(root, local) if local is not None else None
        editable = local.is_dir() if local is not None else None
        engine_paths = inventory(root)
        extras, not_written = _templates(root, harness, install_skills, protect=True)
        files = {
            "pyproject.toml": _pyproject(project, dependency, source, editable, targets=targets),
            "programs/.gitkeep": "",
            "out/.gitignore": "*\n!.gitignore\n",
            ".greenware/workspace.json": "",
            **extras,
        }
        files[".greenware/workspace.json"] = json.dumps(
            {"greenware": "workspace-1", "name": project, "engine_paths": engine_paths,
             "setup": _setup(harness, install_skills, files),
             **({"targets": list(names)} if targets is not None else {})}, indent=2) + "\n"
        _write_workspace(root, root_dirs, files)
    except (FileExistsError, NotADirectoryError, IsADirectoryError) as exc:
        entry = Path(exc.filename).name if exc.filename else "the target path"
        raise GreenwareError("WORKSPACE_EXISTS", f"{entry} conflicts with the requested workspace",
                             "choose another folder or use the existing workspace") from None
    except OSError:
        raise GreenwareError("WORKSPACE_WRITE_FAILED", "could not finish initializing the workspace",
                             "check available space and folder access, then retry") from None
    return InitResult(workspace=shown(root), name=project, harness=harness, files=list(files),
                      greenware="local" if local is not None else dependency.split("==")[1],
                      greenware_source=source, greenware_editable=editable,
                      not_written=not_written, targets=list(names), targets_chosen=targets is not None,
                      engine_paths=engine_paths)
