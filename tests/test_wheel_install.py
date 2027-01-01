"""Packaging smoke test: build a real non-editable wheel, install into a clean venv, and run from outside the repo."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_WHEEL_DATA = {
    "greenware/view/look.wgsl",
    "greenware/ops/workspace_dependency_names.txt",
    "greenware/guide/skills/greenware-author-asset/SKILL.md",
    "greenware/guide/skills/greenware-author-asset/references/construction-techniques.md",
    "greenware/guide/skills/greenware-author-asset/references/program-contract.md",
    "greenware/guide/skills/greenware-check-asset/SKILL.md",
    "greenware/guide/skills/greenware-check-asset/references/picture-comparison.md",
    "greenware/guide/skills/greenware-check-asset/references/testing-a-reviewer.md",
    "greenware/guide/skills/greenware-check-asset/references/verification-and-importers.md",
    "greenware/guide/skills/greenware-humanoid/SKILL.md",
    "greenware/guide/skills/greenware-humanoid/references/face-and-hair.md",
    "greenware/guide/skills/greenware-humanoid/references/figure-families.md",
    "greenware/guide/skills/greenware-humanoid/references/motion.md",
    "greenware/guide/skills/greenware-humanoid/references/retopology.md",
    "greenware/guide/skills/greenware-humanoid/references/secondary-motion.md",
    "greenware/guide/skills/greenware-refine-asset/SKILL.md",
    "greenware/guide/skills/greenware-refine-asset/references/editing-and-revisions.md",
    "greenware/guide/skills/greenware-refine-asset/references/surface-tools.md",
    "greenware/guide/skills/greenware-retopologize/SKILL.md",
    "greenware/guide/skills/greenware-rig-animate/SKILL.md",
    "greenware/guide/skills/greenware-rig-animate/references/imported-motion.md",
    "greenware/guide/skills/greenware-rig-animate/references/pose-correctives.md",
}

OUTSIDE_SCRIPT = r'''
import asyncio
import json
import re
import sys
from pathlib import Path

import greenware

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
pkg_file = Path(greenware.__file__).resolve()
ws = Path.cwd() / "ws"

disc = greenware.discover()
caps = greenware.discover(capabilities=True)
inited = greenware.init(path=str(ws), harness="claude-code")

(ws / "programs" / "crate.gw.py").write_text(
    "from greenware import Asset, box\n"
    "def build(p):\n"
    "    a = Asset('crate')\n"
    "    a.material('wood', base_color=(0.55, 0.35, 0.18), roughness=0.75)\n"
    "    a.part(box(0.5, 0.4, 0.3), group='body', material='wood')\n"
    "    return a\n",
    encoding="utf-8",
)

cfg = json.loads((ws / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["greenware"]


async def check_mcp():
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    transport = StdioTransport(command=cfg["command"], args=cfg["args"], env=cfg.get("env") or None)
    async with Client(transport) as client:
        resources = {str(r.uri) for r in await client.list_resources()}
        skill_uris = sorted(u for u in resources if u.startswith("greenware://skills/"))
        read_count = 0
        for uri in skill_uris:
            body = (await client.read_resource(uri))[0].text
            assert body.strip(), uri
            read_count += 1
        built = await client.call_tool("build", {"program": "programs/crate.gw.py"})
        payload = json.loads(built.content[0].text)
        images = sum(1 for item in built.content[1:] if getattr(item, "type", None) == "image")
        return skill_uris, read_count, payload, images


skill_uris, read_count, payload, images = asyncio.run(check_mcp())
print(json.dumps({
    "pkg_file": str(pkg_file),
    "skills": [s["name"] for s in disc.overview["skills"]],
    "technique_count": len(disc.overview["techniques"]),
    "has_capabilities": caps.capabilities is not None,
    "init_files": inited.files,
    "skill_uris": skill_uris,
    "read_count": read_count,
    "asset": payload["asset"],
    "bundle": payload["bundle"],
    "images": images,
}))
'''


def test_clean_non_editable_wheel_install_works_outside_repo(tmp_path):
    uv = shutil.which("uv")
    assert uv, "uv is required to build and install the wheel"

    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    built = subprocess.run(
        [uv, "build", "--wheel", "--offline", "--no-build-isolation", "--out-dir", str(wheelhouse)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    if built.returncode != 0:
        # Fallback when uv_build isn't installed in the active environment: let uv use its offline build cache.
        built = subprocess.run(
            [uv, "build", "--wheel", "--offline", "--out-dir", str(wheelhouse)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
    assert built.returncode == 0, built.stdout + built.stderr
    (wheel,) = list(wheelhouse.glob("greenware-*.whl"))

    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
    missing = REQUIRED_WHEEL_DATA - names
    assert not missing, f"wheel missing packaged data files: {sorted(missing)}"

    venv = tmp_path / "venv"
    subprocess.run([uv, "venv", str(venv), "--python", sys.executable], check=True, capture_output=True, text=True)
    venv_py = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    venv_cli = venv / ("Scripts/greenware.exe" if sys.platform == "win32" else "bin/greenware")

    # Install locked runtime dependencies from uv's local offline cache, plus the freshly built non-editable wheel.
    reqs = tmp_path / "runtime-reqs.txt"
    exported = subprocess.run(
        [uv, "export", "--locked", "--no-dev", "--no-emit-project", "--no-hashes", "--output-file", str(reqs)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert exported.returncode == 0, exported.stdout + exported.stderr
    install = subprocess.run(
        [uv, "pip", "install", "--offline", "--no-deps", "--python", str(venv_py), "-r", str(reqs), str(wheel)],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert install.returncode == 0, install.stdout + install.stderr

    outside = tmp_path / "outside"
    outside.mkdir()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    # Verify installed console script works outside repo.
    cli_proc = subprocess.run(
        [str(venv_cli), "discover", "--json"],
        cwd=outside, env=env, capture_output=True, text=True, check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stdout + cli_proc.stderr
    cli_disc = json.loads(cli_proc.stdout.strip().splitlines()[-1])
    assert len(cli_disc["overview"]["skills"]) == 3 and cli_disc["overview"]["techniques"]

    # Verify non-editable site-packages import, init, MCP skill+reference reads, and real build with PNG images.
    run = subprocess.run(
        [str(venv_py), "-c", OUTSIDE_SCRIPT],
        cwd=outside, env=env, capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    result = json.loads(run.stdout.strip().splitlines()[-1])

    pkg_path = Path(result["pkg_file"]).resolve()
    assert pkg_path.is_relative_to(venv.resolve()), f"imported from repo instead of installed wheel: {pkg_path}"
    assert not pkg_path.is_relative_to(ROOT.resolve())
    assert len(result["skills"]) == 3 and result["technique_count"] >= 4 and result["has_capabilities"]
    assert ".claude/skills/greenware-author-asset/SKILL.md" in result["init_files"]
    assert ".agents/skills/greenware-author-asset/SKILL.md" in result["init_files"]
    # A fresh author workspace exposes three primary and three specialist skills.
    # Each has both its entry URI and a SKILL.md URI. Fourteen reference files are linked.
    files = {path.removeprefix("greenware/guide/skills/") for path in REQUIRED_WHEEL_DATA
             if path.startswith("greenware/guide/skills/")}
    entries = {path.split("/")[0] for path in files}
    expected = sorted(f"greenware://skills/{name}" for name in files | entries)
    assert len(expected) == 26
    assert result["skill_uris"] == expected
    assert result["read_count"] == len(expected)
    assert result["asset"] == "crate" and result["images"] >= 2

    # Verify the generated workspace pyproject.toml from a wheel install locks cleanly offline with uv!
    lock = subprocess.run(
        [uv, "lock", "--offline"],
        cwd=outside / "ws", env=env, capture_output=True, text=True, check=False,
    )
    assert lock.returncode == 0, lock.stdout + lock.stderr
