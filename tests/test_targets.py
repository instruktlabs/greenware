"""M1-59: a workspace declares its targets, and the MCP server, matrix and the guide follow them."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import three_ways as tw

ALWAYS = {"build", "build_many", "picture", "measure", "check", "matrix", "compare_views", "qa_run", "discover", "source",
          "edit"}


@pytest.fixture
def ws(tmp_path, monkeypatch):
    assert "error" not in tw.sdk("init", path=str(tmp_path / "ws"), harness="claude-code")
    monkeypatch.chdir(tmp_path / "ws")
    return tmp_path / "ws"


def _listed(**kw) -> set[str]:
    from fastmcp import Client

    from greenware.ops.mcp import server

    async def ask():
        async with Client(server(**kw)) as client:
            return {t.name for t in await client.list_tools()}

    return asyncio.run(ask())


def _cli(*argv: str) -> tuple[int, dict]:
    run = subprocess.run([sys.executable, "-m", "greenware", "targets", *argv, "--json"], capture_output=True,
                         text=True, encoding="utf-8")
    return run.returncode, json.loads(run.stdout)


def _target(*names: str) -> dict:
    from greenware.ops.targets import targets

    return targets(use=list(names)).model_dump()


@pytest.mark.parametrize("targets, also", [
    (None, set()),
    (["three", "blender"], {"update", "importers"}),
    (["three"], set()),
    (["unreal"], {"update", "importers"}),
    (["roblox", "godot"], {"roblox"}),
])
def test_the_mcp_server_lists_the_declared_targets_tools(ws, targets, also):
    if targets:
        _target(*targets)
    assert _listed() == ALWAYS | also
    assert _listed(everything=True) == ALWAYS | {"update", "importers", "roblox", "init", "sheet"}


def test_the_default_tool_list_is_small(ws):
    """Every session pays for the list. Recorded 10 December 2026 with all 13: see the progress log."""
    from fastmcp import Client

    from greenware.ops.mcp import server

    async def size(**kw):
        async with Client(server(**kw)) as client:
            return sum(len(json.dumps(t.model_dump(mode="json"))) for t in await client.list_tools())

    assert asyncio.run(size()) < asyncio.run(size(everything=True)) * .85
    _target("three")
    assert asyncio.run(size()) < asyncio.run(size(everything=True)) * .75


def test_a_tool_that_is_not_listed_still_answers(ws):
    _target("three")
    assert "error" not in tw.mcp("importers")


def test_the_command_changes_the_targets_and_nothing_else(ws):
    assert _cli() == (0, {"workspace": ".", "targets": [], "chosen": False})
    before = {p: p.read_bytes() for p in ws.rglob("*") if p.is_file()}
    assert _cli("--use", "unreal", "three") == (0, {"workspace": ".", "targets": ["three", "unreal"], "chosen": True})
    after = {p: p.read_bytes() for p in ws.rglob("*") if p.is_file()}
    marker = ws / ".greenware" / "workspace.json"
    assert {p for p in after if after[p] != before.get(p)} == {marker}
    kept = json.loads(marker.read_text(encoding="utf-8"))
    assert kept["targets"] == ["three", "unreal"] and kept["greenware"] == "workspace-1" and kept["name"]


def test_a_wrong_target_is_refused_with_the_choices(ws, tmp_path, monkeypatch):
    code, answer = _cli("--use", "maya")
    errors = [answer["error"], tw.every_route("init", path="new", targets=["maya"])["error"]]
    for error in errors:
        assert error["code"] == "BAD_ARGUMENT" and "maya" in error["message"] and "unreal" in error["next"]
    assert code == 2 and not Path("new").exists()
    monkeypatch.chdir(tmp_path)
    assert _cli("--use", "three")[1]["error"]["code"] == "NO_WORKSPACE"


def test_init_writes_and_prints_them(tmp_path, monkeypatch):
    from greenware import init

    monkeypatch.chdir(tmp_path)
    chosen = init(path="game", harness="codex", targets=["unreal", "blender"])
    assert "blender, unreal" in chosen.text() and "the default" not in chosen.text()
    plain = init(path="plain", harness="codex")
    assert "none   (the default" in plain.text() and "greenware targets --use" in plain.text()
    # The guide asks about readers only when an import check is needed.
    guide = Path("game/AGENTS.md").read_text(encoding="utf-8")
    assert guide == Path("plain/AGENTS.md").read_text(encoding="utf-8")
    asks = guide.index("External readers are optional")
    assert guide.index("capabilities") < asks < guide.index("## The loop")


def test_the_step_outside_a_workspace_works(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, answer = _cli("--use", "three")
    assert code and answer["error"]["next"].endswith("make one with greenware init"), answer
    run = subprocess.run([sys.executable, "-m", "greenware", "init"], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert _cli("--use", "three")[1]["targets"] == ["three"]


@pytest.mark.parametrize("written, read", [(["maya", "unreal"], ["unreal"]), ([], []),
                                           ("unreal", []), ([["unreal"]], [])])
def test_a_target_greenware_does_not_know_costs_the_others_nothing(ws, written, read):
    path = ws / ".greenware" / "workspace.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "targets": written}), encoding="utf-8")
    assert tw.sdk("discover", capabilities=True)["capabilities"]["targets"]["declared"] == read


def test_matrix_with_no_list_runs_the_declared_targets(ws, monkeypatch):
    from greenware.ops import matrix as module

    ran = []

    def engine(name, bundle, out):
        ran.append(name)
        return module.EngineReport(engine=name, ok=True), None

    monkeypatch.setattr(module, "_engine_report", engine)
    built = tw.sdk("build", program="programs/a.gw.py", text="from greenware import Asset, box\n\ndef build(p):\n"
                   "    a = Asset('a')\n    a.part(box(1, 1, 1), group='g', material='wood')\n    return a\n")
    error = tw.every_route("matrix", bundle=built["bundle"])["error"]
    assert error["code"] == "BAD_ARGUMENT" and "no external" in error["message"]
    assert "--engines three" in error["next"] and "greenware targets --use three" in error["next"]
    assert ran == []
    assert "error" not in tw.sdk("matrix", bundle=built["bundle"], engines=["godot"])
    assert ran == ["godot"] and not _cli()[1]["chosen"]
    for targets, engines in ((["three", "blender"], ["blender", "three"]), (["roblox", "godot"], ["godot"]),
                             (["unreal", "unity", "godot", "blender", "three"],
                              ["unreal", "unity", "godot", "blender", "three"])):
        if targets:
            _target(*targets)
        ran.clear()
        assert "error" not in tw.sdk("matrix", bundle=built["bundle"])
        assert ran == engines
    _target("roblox")
    error = tw.sdk("matrix", bundle=built["bundle"])["error"]
    assert "targets" in error["message"] and "engines=" in error["next"]


def test_default_matrix_names_each_target_that_still_needs_a_separate_check(ws, monkeypatch):
    from greenware.ops import matrix as module

    _target("three", "roblox", "sbox")
    built = tw.sdk("build", program="programs/chair.gw.py", text="""from greenware import Asset, box
def build(p):
    chair = Asset("chair")
    chair.part(box(1, 1, 1), group="seat", material="wood")
    return chair
""")
    ran = []

    def engine(name, bundle, out):
        ran.append(name)
        return module.EngineReport(engine=name, ok=True), None

    monkeypatch.setattr(module, "_engine_report", engine)
    result = module.matrix(bundle=built["bundle"])
    assert ran == ["three"] and result.ok
    assert set(result.separate_targets) == {"roblox", "sbox"}
    assert "--engines roblox" in result.separate_targets["roblox"]
    assert "importers --sbox" in result.separate_targets["sbox"]
    assert "only three." in result.text() and result.text().count("not checked here") == 2
    assert result.model_dump()["separate_targets"] == result.separate_targets
    explicit = module.matrix(bundle=built["bundle"], engines=["roblox"])
    assert ran == ["three", "roblox"]
    assert "separate_targets" not in explicit.model_dump() and "not checked here" not in explicit.text()


def test_the_capabilities_answer_names_them(ws):
    said = tw.every_route("discover", capabilities=True)["capabilities"]["targets"]
    assert said["declared"] == [] and said["chosen"] is False
    assert "greenware targets --use" in said["change"]
    _target("unreal")
    said = tw.sdk("discover", capabilities=True)["capabilities"]["targets"]
    assert said["declared"] == ["unreal"] and said["chosen"] is True


def test_a_workspace_file_that_cannot_be_read_gives_the_default(ws):
    (ws / ".greenware" / "workspace.json").write_text("not JSON", encoding="utf-8")
    assert _listed() == ALWAYS


def test_picture_with_no_camera_is_the_review_sheet(ws):
    built = tw.sdk("build", program="programs/a.gw.py", text="from greenware import Asset, box\n\ndef build(p):\n"
                   "    a = Asset('a')\n    a.part(box(1, 1, 1), group='g', material='wood')\n"
                   "    a.part(box(.1, .1, .1, at=(0, 0, 1)), group='top', material='metal')\n    return a\n")
    sheet = tw.every_route("sheet", bundle=built["bundle"])
    assert tw.every_route("picture", bundle=built["bundle"]) == sheet
    assert tw.sdk("picture", bundle=built["bundle"], kind="sheet", parts=["top"]) == \
        tw.sdk("sheet", bundle=built["bundle"], parts=["top"])


@pytest.mark.parametrize("kind, name, tiles", [
    ("distances", "sheet.png", {"side", "distance", "scale"}), ("values", "values.png", {"value"}),
    ("wind", "wind.png", {"wind"})])
def test_each_review_preset_gives_its_own_picture(ws, kind, name, tiles):
    text = ("from greenware import Asset, box, drop, stem\n\ndef build(p):\n    a = Asset('a')\n"
            "    a.part(stem(.5, .02), group='g', material='leaf', values={'dry': .5})\n"
            "    a.part(box(.1, .1, .1, at=(.2, 0, .05)), group='h', material='wood')\n"
            "    a.behaviour('wind')\n    a.levels(g='keep', h=drop(1))\n    return a\n")
    built = tw.sdk("build", program="programs/a.gw.py", text=text)
    assert "error" not in built, built
    body, images = tw.mcp_with_images("picture", bundle=built["bundle"], kind=kind)
    assert [Path(p).name for p in body["pictures"]] == [name] and len(images) == 1
    assert {t["kind"] for t in body["tiles"]} == tiles, body["tiles"]


@pytest.mark.parametrize("extra", [{"views": [{"at": "asset:all", "fit": True}]}, {"size": 512}, {"level": 1},
                                   {"each": True}, {"name": "mine"}, {"grid": [1, 2]}])
def test_the_review_sheet_takes_no_framing(ws, extra):
    error = tw.sdk("picture", bundle="out/none", kind="sheet", **extra)["error"]
    assert error["code"] == "BAD_ARGUMENT" and next(iter(extra)) in error["message"] and "views=" in error["next"]


def test_the_picture_tool_is_no_larger_for_it():
    """3,530 characters on 10 December 2026, before it drew the sheet."""
    from fastmcp import Client

    from greenware.ops.mcp import server

    async def size():
        async with Client(server()) as client:
            (tool,) = [t for t in await client.list_tools() if t.name == "picture"]
            return len(json.dumps(tool.model_dump(mode="json")))

    assert asyncio.run(size()) <= 3530


def test_picture_with_parts_alone_is_the_sheet_of_those_parts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    built = tw.sdk("build", program="a.gw.py", text="from greenware import Asset, box\n\ndef build(p):\n"
                   "    a = Asset('a')\n    a.part(box(.1, .1, .1), group='g', material='wood')\n"
                   "    a.part(box(.1, .1, .1, at=(.2, 0, 0)), group='h', material='wood')\n    return a\n")
    picture = tw.sdk("picture", bundle=built["bundle"], parts=["g"])
    drawn = [Path(p).read_bytes() for p in picture["pictures"]]
    sheet = tw.sdk("sheet", bundle=built["bundle"], parts=["g"])
    assert [Path(p).read_bytes() for p in sheet["pictures"]] == drawn and picture["tiles"] == sheet["tiles"]
