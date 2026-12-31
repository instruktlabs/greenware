"""The experimental helpers for posed surfaces as a set: marked, found, documented, and light until one is called."""
import ast
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import greenware
from greenware.errors import GreenwareError
from greenware.guide.catalog import all_entries
from greenware.ops.discover import discover

ROOT = Path(__file__).parents[1]
PACKAGE = Path(greenware.__file__).parent
EXPERIMENTAL = "Experimental: names and results may change between releases."
MODULES = ("correctives", "folds", "guides", "stability")
GUIDE = ROOT / "docs" / "pose-correctives.md"
SKILL = PACKAGE / "guide" / "skills" / "greenware-rig-animate" / "references" / "pose-correctives.md"


def test_every_module_guide_and_entry_says_it_is_experimental():
    for name in MODULES:
        text = (PACKAGE / "motion" / f"{name}.py").read_text(encoding="utf-8")
        assert EXPERIMENTAL in ast.get_docstring(ast.parse(text)), name
    for path in (GUIDE, SKILL):
        assert EXPERIMENTAL in path.read_text(encoding="utf-8"), path
    entry = next(e for e in all_entries() if e["id"] == "technique:deformation-correctives")
    assert EXPERIMENTAL in entry["contract"].values()


def test_a_search_for_any_function_finds_it_with_its_arguments():
    entry = next(e for e in all_entries() if e["id"] == "technique:deformation-correctives")
    for name in MODULES:
        module = __import__(f"greenware.motion.{name}", fromlist=["*"])
        for made in module.__all__:
            if isinstance(getattr(module, made), type):
                continue
            assert discover(query=made).model_dump()["matches"][0]["id"] == entry["id"], made
            assert f"{name}.{made}(" in str(entry["contract"]), made


@pytest.mark.parametrize("query", ["corrective shapes", "skin collapses at the elbow", "candy wrapper",
                                   "pose corrective"])
def test_the_words_for_the_fault_lead_there(query):
    assert "technique:deformation-correctives" in [m["id"] for m in discover(query=query).model_dump()["matches"][:3]]


def test_loading_them_loads_no_optional_package():
    code = (f"import sys; from greenware.motion import {', '.join(MODULES)}; "
            "print([m for m in ('scipy', 'igl') if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert done.stdout.strip() == "[]"


def test_without_scipy_the_fold_fit_names_the_command_that_installs_it(monkeypatch):
    from greenware.motion.folds import fit_fold_limits

    for module in [m for m in sys.modules if m.split(".")[0] == "scipy"]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.setitem(sys.modules, "scipy", None)
    pose = np.array([[[0., 0, 0], [1, 0, 0], [.5, 1, 0], [.5, -.3, 1]]])
    with pytest.raises(GreenwareError) as refused:
        fit_fold_limits(pose, [[0, 1, 2], [1, 0, 3]], [[1]], np.ones(4, bool), angle_deg=20, distance=.1)
    assert refused.value.code == "MISSING_PACKAGE" and "fit_fold_limits" in refused.value.message
    assert "scipy" in refused.value.next and sys.executable in refused.value.next


def test_the_code_in_the_guide_runs_and_the_elbow_it_mends_is_mended():
    pytest.importorskip("scipy")
    blocks = re.findall(r"^```python\n(.*?)^```", GUIDE.read_text(encoding="utf-8"), re.M | re.S)
    shared = {}
    for number, block in enumerate(blocks):
        exec(compile(block, f"{GUIDE.name}, block {number}", "exec"), shared)

    def sharpest(points):
        """The largest angle between two triangles with a common edge, worked out one edge at a time."""
        a, b, c = points[shared["faces"]].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        beside = {}
        for row, face in enumerate(shared["faces"].tolist()):
            for edge in zip(face, face[1:] + face[:1]):
                beside.setdefault(frozenset(edge), []).append(row)
        return max(np.degrees(np.arccos(np.clip(normals[x] @ normals[y], -1, 1)))
                   for x, y in (rows for rows in beside.values() if len(rows) == 2))

    bend = shared["bend"]
    assert sharpest(bend(80)) == pytest.approx(125, abs=1) and shared["fit"].after.max() == pytest.approx(30, abs=1)
    assert sharpest(bend(70)) == pytest.approx(84, abs=1) and sharpest(shared["between"]) == pytest.approx(33, abs=1)
