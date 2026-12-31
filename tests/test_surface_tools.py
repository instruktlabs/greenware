"""The experimental surface helpers as a set: marked, found, documented, and light until one is called."""
import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

import greenware
from greenware._optional import PACKAGES, needed_by
from greenware.errors import GreenwareError
from greenware.guide.catalog import all_entries
from greenware.ops.discover import discover

ROOT = Path(__file__).parents[1]
PACKAGE = Path(greenware.__file__).parent
EXPERIMENTAL = "Experimental: names and results may change between releases."
MODULES = ("diffusion", "exposure", "fairing", "patch", "picking", "sculpt", "slivers")
GUIDES = ("surface-hits.md", "surface-patches.md")
SKILL = PACKAGE / "guide" / "skills" / "greenware-refine-asset" / "references" / "surface-tools.md"
FLAT = [[0., 0, 0], [1, 0, 0], [0, 1, 0], [-1, -1, 0]], [[0, 1, 2], [0, 2, 3], [0, 3, 1]]


def test_every_module_guide_and_entry_says_it_is_experimental():
    for name in MODULES:
        text = (PACKAGE / "measure" / f"{name}.py").read_text(encoding="utf-8")
        assert EXPERIMENTAL in ast.get_docstring(ast.parse(text)), name
    for path in (*(ROOT / "docs" / name for name in GUIDES), SKILL):
        assert EXPERIMENTAL in path.read_text(encoding="utf-8"), path.name
    entry = next(e for e in all_entries() if e["id"] == "technique:surface-tools")
    assert EXPERIMENTAL in entry["contract"].values()


def test_a_search_for_any_function_finds_it_with_its_arguments():
    for name in MODULES:
        module = __import__(f"greenware.measure.{name}", fromlist=["*"])
        for made in module.__all__:
            if isinstance(getattr(module, made), type):
                continue
            first = discover(query=made).model_dump()["matches"][0]
            assert first["id"] == "technique:surface-tools", made
            entry = next(e for e in all_entries() if e["id"] == first["id"])
            assert f"{name}.{made}(" in str(entry["contract"]), made


@pytest.mark.parametrize("query", ["sliver", "dent", "repair a mesh", "transfer relief", "triangle under a pixel"])
def test_the_words_for_the_fault_lead_there(query):
    assert discover(query=query).model_dump()["matches"][0]["id"] == "technique:surface-tools"


def test_loading_them_loads_no_optional_package():
    code = (f"import sys; from greenware.measure import {', '.join(MODULES)}; "
            "print([m for m in ('scipy', 'igl') if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert done.stdout.strip() == "[]"


def test_a_missing_package_is_named_with_the_command_that_installs_it(monkeypatch):
    from greenware.measure.diffusion import diffuse_field
    from greenware.measure.exposure import exposure
    from greenware.measure.patch import disk_chart, sample_chart
    from greenware.measure.picking import pick_surface
    from greenware.measure.sculpt import edit_surface, nearest_samples

    for module in [m for m in sys.modules if m.split(".")[0] in PACKAGES]:
        monkeypatch.delitem(sys.modules, module)
    for name in PACKAGES:
        monkeypatch.setitem(sys.modules, name, None)
    points, faces = FLAT
    handle = pick_surface([[x, y, 1] for x, y, _ in points], faces, [[.2, .2]])
    calls = {
        "diffuse_field": ("scipy", lambda: diffuse_field(points, faces, [0., 1, 0, 0], sigma=1)),
        "disk_chart": ("scipy", lambda: disk_chart(points, faces, [p[:2] for p in points])),
        "sample_chart": ("scipy", lambda: sample_chart([p[:2] for p in points], faces, [[.2, .2]])),
        "exposure": ("igl", lambda: exposure(points, faces, [[0, 0, 1]], [[0, 0, 1]], radius=1, bias=.1)),
        "nearest_samples": ("igl", lambda: nearest_samples(points, faces, [[0, 0, 1]], max_distance=2)),
        "edit_surface": ("igl", lambda: edit_surface(points, faces, handle, [[0, 0, 1]], radius=1)),
    }
    for helper, (name, call) in calls.items():
        with pytest.raises(GreenwareError) as refused:
            call()
        assert refused.value.code == "MISSING_PACKAGE" and helper in refused.value.message
        assert PACKAGES[name][1] in refused.value.next and sys.executable in refused.value.next


@pytest.mark.parametrize("fault", [ImportError("a DLL is missing"),
                                   ModuleNotFoundError("No module named 'part'", name="part")])
def test_a_package_that_is_there_and_broken_says_so_itself(fault):
    with pytest.raises(type(fault)) as raised, needed_by("diffuse_field"):
        raise fault
    assert raised.value is fault


def test_the_packages_named_are_the_ones_the_extras_bring():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    for _, package, extra in PACKAGES.values():
        assert package in extras[extra]


@pytest.mark.parametrize("name", GUIDES)
def test_the_code_in_a_guide_runs(name):
    pytest.importorskip("igl")
    pytest.importorskip("scipy")
    blocks = re.findall(r"^```python\n(.*?)^```", (ROOT / "docs" / name).read_text(encoding="utf-8"), re.M | re.S)
    shared = {}
    for number, block in enumerate(blocks):
        exec(compile(block, f"{name}, block {number}", "exec"), shared)
    assert blocks


def test_the_script_in_the_skill_finds_the_place_a_saved_view_shows(tmp_path, monkeypatch):
    """The same script on a real picture agreed with its pixels. Here the view is written by hand, with no renderer."""
    pad = greenware.draw(greenware.box(.4, .4, .1, radius=.03))
    view = {"eye": [.5, -.9, .6], "target": [0, 0, .05], "up": [0, 0, 1], "fov_deg": 40., "size": [641, 481]}
    pictures = tmp_path / "out" / "lamp" / "pictures"
    pictures.mkdir(parents=True)
    (pictures / "before.cameras.json").write_text(json.dumps({"views": [view]}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(greenware, "read", lambda bundle: SimpleNamespace(parts=[pad]))
    script = re.search(r"^```\n(.*?)^```", SKILL.read_text(encoding="utf-8"), re.M | re.S).group(1)
    made = {}
    exec(compile(script, SKILL.name, "exec"), made)
    assert made["hit"].covered.all()  # the pixel in the middle of the picture shows the view's target, on the top
    assert made["hit"].interpolate(pad.positions)[0] == pytest.approx([0, 0, .05], abs=1e-6)
