"""Local environment checks. Never run a program found on PATH to identify it."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig

from pydantic import BaseModel, Field

from greenware.errors import GreenwareError


class ClientReport(BaseModel):
    ok: bool
    version: str
    interpreter: str
    package: str
    launcher: str | None
    python: str
    system: str
    workspace: str | None
    engines: dict[str, bool]
    runnable: list[str] | None = Field(default=None, exclude_if=lambda v: v is None)
    notes: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)
    smoke: dict | None
    issues: list[str]

    def text(self) -> str:
        readers = self.runnable if self.runnable is not None else [k for k, v in self.engines.items() if v]
        available = ", ".join(readers)
        lines = [f"Greenware {self.version}  {self.system}  Python {self.python}",
                 f"Python     {self.interpreter}", f"Package    {self.package}",
                 f"Launcher   {self.launcher or 'not on PATH'}",
                 f"Workspace  {self.workspace or 'none'}",
                 f"Readers    {available or 'none detected'} (optional)"]
        lines.extend(f"Note       {note}" for note in self.notes)
        if self.smoke:
            w, h = self.smoke["preview"]
            lines.append(f"Verified   CLI and Python discovery, GLB rebuild and {w} x {h} preview")
        if self.ok:
            lines.append("Client checks passed." if self.smoke else
                         "Environment checks passed. Try greenware doctor --smoke to verify a build.")
        return "\n".join(lines + [f"next: {x}" for x in self.issues])


def _smoke(version: str) -> dict:
    from PIL import Image
    from greenware.ops.trust import _record
    from greenware.scratch import _restricted_windows_process, scratch_directory

    # Use a fresh directory and the current interpreter. Never load an existing user's program.
    # A restricted token may be unable to enter a normal TemporaryDirectory.
    # Only inherit permissions from the owner's state directory, outside any project.
    parent = _record().parent if _restricted_windows_process() else None
    with scratch_directory("gw-doctor-", parent=parent) as area:
        project = area / "probe"
        env = {**os.environ, "GREENWARE_BUILT_LIST": str(area / "state" / "built.txt"),
               "PYTHONUTF8": "1"}
        def run(*args):
            proc = subprocess.run([sys.executable, "-P", "-m", "greenware", *args, "--json"],
                                  env=env, cwd=project if project.is_dir() else area, capture_output=True, text=True,
                                  encoding="utf8", errors="replace", timeout=120)
            try:
                data = json.loads(proc.stdout)
            except ValueError:
                raise ValueError(f"Cannot run {args[0]} with this Python. "
                                 "Verify python -m greenware discover --capabilities outside the checkout.") from None
            if proc.returncode or data.get("ok") is False:
                reason = data.get("error") or data
                raise ValueError(f"{args[0]} failed. {reason.get('message', '')} "
                                 f"{reason.get('next', 'Run that step separately for details.')}")
            return data

        run("init", "--path", "probe")
        if run("discover", "--capabilities")["capabilities"]["greenware"] != version:
            raise ValueError("The child process imported another version. Check PYTHONPATH and the active environment.")
        (project / "programs" / "probe.gw.py").write_text(
            'from greenware import Asset, box\n\nPARAMS = {}\n\n'
            'def build(p):\n    asset = Asset("probe")\n'
            '    asset.part(box(0.4, 0.3, 0.2), group="body", material="wood", at=(0, 0, 0.1))\n'
            '    return asset\n', encoding="utf8")
        run("build", "--program", "programs/probe.gw.py", "--out", "out")
        report = run("check", "--bundle", "out/probe")
        folder = project / "out" / "probe"
        with (folder / "probe.glb").open("rb") as stream:
            if stream.read(4) != b"glTF" or not report.get("ok"):
                raise ValueError("The test GLB did not verify. Run greenware check on a fresh bundle.")
        with Image.open(folder / "sheet.png") as sheet:
            sheet.load()
            return {"verified": True, "preview": list(sheet.size)}


def _has_playwright() -> bool:
    try:
        return importlib.util.find_spec("playwright.sync_api") is not None
    except (ImportError, ValueError):
        return False


def _opencv_problem() -> str | None:
    """What is wrong with the installed OpenCV. opencv-python, opencv-contrib-python and their headless forms all
    write one cv2 folder: the last one installed wins, and removing one takes files from the others."""
    from importlib import metadata

    from greenware.errors import Fault
    from greenware.measure._pictures import opencv

    # By the files each package's record lists, whether or not they are still there. An entry that owns none is no
    # clash: some package managers add one under a second name.
    sharing = sorted({d.name for d in metadata.distributions() if "opencv" in (d.name or "").lower()
                      and any(line.startswith("cv2/") for line in (d.read_text("RECORD") or "").splitlines())})
    again = "install opencv-python-headless (python -m pip install, or uv pip install)"
    if len(sharing) > 1:
        return (f"{' and '.join(sharing)} are installed together, and they overwrite each other's cv2 files. Uninstall "
                f"them all, then {again}. Give a project that needs another OpenCV package an environment of its own.")
    try:
        opencv()
    except Fault as fault:
        return f"{fault}. " + (f"Uninstall {sharing[0]}, then {again}." if sharing else f"I{again[1:]}.")
    return None


def doctor(smoke: bool = False) -> ClientReport:
    """Check this Python, Greenware install, workspace, build record storage and optional readers.

    Args:
        smoke: also run CLI discovery and build, verify and inspect a temporary example using this interpreter.
    """
    import greenware
    from greenware.guide.catalog import capabilities_report
    from greenware.ops.trust import probe_record

    info = capabilities_report()
    launcher = shutil.which("greenware")
    issues = []
    if launcher is None:
        issues.append("The launcher is missing from PATH. Use python -m greenware or activate the environment.")
    elif Path(launcher).absolute().parent.resolve() != Path(sysconfig.get_path("scripts")).resolve():
        issues.append("The launcher is in a different scripts directory. Check PATH or use python -m greenware.")
    if problem := probe_record():
        issues.append(problem)
    if problem := _opencv_problem():
        issues.append(problem)
    result = None
    if smoke:
        try:
            result = _smoke(greenware.__version__)
        except GreenwareError as exc:
            issues.append(f"{exc.message} {exc.next}")
        except subprocess.TimeoutExpired:
            issues.append("The test timed out. Check the graphics device and retry the build separately.")
        except (OSError, ValueError, KeyError) as exc:
            issues.append(f"Scratch check failed. {exc}")
    targets = info.get("targets")
    runnable = list(targets["runnable"]) if isinstance(targets, dict) and "runnable" in targets else None
    notes = []
    if info["engines"].get("three") and not _has_playwright():
        notes.append('three.js found Chrome, but playwright is not installed (install with pip install "greenware[three]")')
    if info.get("importers") is False:
        notes.append("importers were not found; matrix cannot run until importers are available")
    return ClientReport(ok=not issues, version=greenware.__version__, interpreter=sys.executable,
                        package=str(Path(greenware.__file__).parent), launcher=launcher,
                        python=platform.python_version(), system=f"{platform.system()} {platform.machine()}",
                        workspace=info["workspace"]["root"], engines=info["engines"], runnable=runnable,
                        notes=notes, smoke=result, issues=issues)
