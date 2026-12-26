from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = ROOT / "tests" / "programs"


def pytest_configure(config):
    """Keep the suite's builds off the user's own list of what they have built (greenware.ops.trust)."""
    os.environ.setdefault("GREENWARE_BUILT_LIST", str(Path(tempfile.mkdtemp(prefix="gw-built-")) / "built.txt"))
    os.environ.setdefault("GREENWARE_TEST_REUSE_CHILD", "1")
    config.addinivalue_line("markers", "cold_editors: start every editor cold, also in the engine stage that keeps "
                                       "warm editors (src/greenware/matrix/warm.py)")


# What a test says when it starts editors or matrix runs of its own, which could open an engine project while a warm
# editor holds it: in such a test Unreal and Unity stay cold. Read from the test, its module's fixtures and the
# module's functions it calls, at any depth.
OWN_LAUNCHES = ("engine_path", "_unity_project", "projects_dir", "subprocess", "cli(", "every_route")


@lru_cache(maxsize=None)
def _module_functions(path: Path) -> dict[str, tuple[str, frozenset]]:
    import ast

    text = path.read_text(encoding="utf-8")
    found = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            called = frozenset(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
            found[node.name] = (ast.get_source_segment(text, node) or "", called)
    return found


@lru_cache(maxsize=None)
def _launches_its_own(path: Path, names: tuple[str, ...]) -> bool:
    try:
        functions = _module_functions(path)
    except (OSError, SyntaxError, ValueError):
        return True
    own = OWN_LAUNCHES + (("three_ways(",) if os.environ.get("GREENWARE_ALL_ROUTES") == "1" else ())
    seen, todo = set(), list(names)
    while todo:
        name = todo.pop()
        if name in seen or name not in functions:
            continue
        seen.add(name)
        source, called = functions[name]
        if any(word in source for word in own):
            return True
        todo += called
    return False


@pytest.fixture(autouse=True)
def _cold_editors_when_needed(request):
    """A test about cold starts keeps them while the engine stage keeps warm editors for the rest (the cold_editors
    mark). A test that launches on engine projects itself gets them free of warm editors."""
    marked = request.node.get_closest_marker("cold_editors") is not None
    own = (request.node.get_closest_marker("engine") is not None and getattr(request, "function", None) is not None
           and _launches_its_own(request.node.path, (request.function.__name__, *request.fixturenames)))
    if not marked and not own:
        yield
        return
    from greenware.matrix import warm

    if marked:
        with warm.cold_editors():
            yield
        return
    warm.park(warm.PROJECT_ENGINES)
    with warm.cold_editors(warm.PROJECT_ENGINES):
        yield


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A scratch working directory holding copies of the test programs."""
    progs = tmp_path / "programs"
    shutil.copytree(PROGRAMS, progs)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def validate_glbs(paths: list[Path]) -> list[dict]:
    """The Khronos glTF validator's summary for each GLB."""
    import json
    import os

    node = shutil.which("node")
    assert node, "node is needed for the glTF validator"
    env = {**os.environ, "GW_VALIDATOR_JSON": "1"}
    proc = subprocess.run([node, str(ROOT / "tools" / "validate-gltf.mjs"), *map(str, paths)],
                          capture_output=True, text=True, cwd=ROOT, env=env)
    reports = json.loads(proc.stdout)
    assert len(reports) == len(paths)
    return reports
