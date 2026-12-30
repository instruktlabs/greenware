"""M1-53: each operation, once, on a small fixture, through the SDK, the CLI and MCP, with the three answers compared.

Every other test that calls `three_ways` runs the SDK alone by default, and all three routes when
GREENWARE_ALL_ROUTES=1 (the gate). The case list is held to the operations table, so a new operation needs one."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from greenware.ops.table import load_all
from helpers import three_ways as tw
from test_matrix_loaded import stand_in  # noqa: F401  a stand-in Blender, for matrix

BOX = "programs/box.gw.py"


def _good(answer: dict) -> dict:
    assert "error" not in answer, answer
    return answer


def _bundle() -> str:
    return tw.sdk("build", program=BOX)["bundle"]


def _build(_):
    answer = _good(tw.every_route("build", program=BOX, params={"width": 0.5}))
    assert answer["asset"] == "box" and answer["parts"] == 1
    assert [Path(p).name for p in answer["pictures"]] == ["sheet.png", "values.png"] and len(tw.LAST_IMAGES) == 2


def _check(_):
    assert _good(tw.every_route("check", bundle=_bundle()))["ok"] is True


def _qa_run(_):
    import json

    from PIL import Image

    pytest.importorskip("cv2")
    Image.new("RGB", (32, 32), "blue").save("panel.png")
    sample = dict(name="left", camera="left", light="studio", pose="closed", split="holdout",
                  before="panel.png", after="panel.png")
    Path("capture.json").write_text(json.dumps(dict(schema="greenware.capture/1", asset="panel",
                                                  scene="bench", views=[sample])))
    answer = _good(tw.every_route("qa_run", before=lambda: shutil.rmtree("inspection", ignore_errors=True),
                                  manifest="capture.json", out="inspection"))
    assert len(answer["pictures"]) == len(tw.LAST_IMAGES) == 1
    assert answer["splits"]["holdout"]["changed_px"] == 0
    assert Path(answer["review"]).is_file()


def _compare_views(_):
    pytest.importorskip("cv2")
    # Opaque Greenware pictures can go straight into comparison without an object mask.
    draw = _good(tw.sdk("picture", bundle=_bundle(), views=[{"eye": [1.2, -2, 0.8], "target": [0, 0, 0.2]}]))
    image = draw["pictures"][0]
    answer = _good(tw.every_route("compare_views", before=lambda: shutil.rmtree("review", ignore_errors=True),
                                  out="review", pairs={"box": {"before": image, "after": image}}))
    assert len(answer["pictures"]) == len(tw.LAST_IMAGES) == 1
    assert answer["views"]["box"]["changed_px"] == 0
    assert Path(answer["report"]).is_file()


def _discover(_):
    assert _good(tw.every_route("discover", query="loft"))["matches"]


def _edit(_):
    Path(".greenware").mkdir()  # a workspace, as init makes one: revisions are kept only in a workspace
    Path(".greenware/workspace.json").write_text('{"greenware": "workspace-1", "name": "t"}\n', encoding="utf-8")
    program = Path(BOX)
    before = program.read_bytes()
    base = tw.sdk("build", program=BOX)["source"]
    answer = _good(tw.every_route("edit", before=lambda: program.write_bytes(before), program=BOX, base=base,
                                  replacements=[{"old": '"width": 0.4', "new": '"width": 0.5'}]))
    assert answer["base"] == base != answer["source"] and answer["replaced"] == 1


def _importers(_):
    answer = _good(tw.every_route("importers", before=lambda: shutil.rmtree("imp", ignore_errors=True), out="imp"))
    assert Path(answer["blender"]).is_file()


def _init(_):
    _good(tw.every_route("init", before=lambda: shutil.rmtree("ws", ignore_errors=True), path="ws"))
    assert Path("ws/.greenware/workspace.json").is_file()


def _matrix(request):
    built, _ = request.getfixturevalue("stand_in")
    request.getfixturevalue("monkeypatch").setenv("STAND_IN_LOADED", "own")
    answer = _good(tw.every_route("matrix", bundle=built.bundle, engines=["blender"]))
    assert answer["ok"] is True and [e["engine"] for e in answer["engines"]] == ["blender"]


def _measure(_):
    assert _good(tw.every_route("measure", bundle=_bundle()))["levels"]


def _picture(_):
    answer = _good(tw.every_route("picture", bundle=_bundle(), views=[{"eye": [1.2, -2, 0.8], "target": [0, 0, 0.2]}]))
    assert len(answer["pictures"]) == len(tw.LAST_IMAGES) == 1


def _roblox(_):
    assert Path(_good(tw.every_route("roblox", bundle=_bundle()))["script"]).is_file()


def _sheet(_):
    answer = _good(tw.every_route("sheet", bundle=_bundle(), sides=["front"]))
    assert len(answer["pictures"]) == len(tw.LAST_IMAGES) >= 1


def _source(_):
    assert _good(tw.every_route("source", program=BOX, find="def build"))["matches"] == 1


def _update(_):
    """A real update needs an editor, and the engine tests run it. Here: the refusal is the same on every route."""
    answer = tw.every_route("update", bundle=_bundle(), scene="no-such.blend", engine="blender", out="revised")
    assert answer["error"]["code"] == "BAD_SCENE"


CASES = {name.lstrip("_"): case for name, case in list(globals().items())
         if name.startswith("_") and name.lstrip("_") in load_all()}


def test_every_operation_has_a_case():
    assert set(CASES) == set(load_all())


@pytest.mark.parametrize("op", sorted(CASES))
def test_the_three_routes_agree(workspace, request, monkeypatch, op):
    monkeypatch.setenv("GREENWARE_CLI_SUBPROCESS", "1")
    CASES[op](request)


def test_the_default_runs_one_route_and_the_gate_runs_three(workspace, monkeypatch):
    ran = []
    for route in ("sdk", "cli", "mcp_with_images"):
        real = getattr(tw, route)
        monkeypatch.setattr(tw, route, lambda op, _real=real, _route=route, **kw: ran.append(_route) or _real(op, **kw))
    monkeypatch.delenv("GREENWARE_ALL_ROUTES", raising=False)
    alone = tw.three_ways("source", program=BOX)
    assert ran == ["sdk"]
    monkeypatch.setenv("GREENWARE_ALL_ROUTES", "1")
    ran.clear()
    assert tw.three_ways("source", program=BOX) == alone
    assert ran == ["sdk", "cli", "mcp_with_images"]


def test_a_route_that_answers_differently_is_caught(workspace, monkeypatch):
    real = tw.cli
    monkeypatch.setattr(tw, "cli", lambda op, **kw: {**real(op, **kw), "lines": -1})
    with pytest.raises(AssertionError, match="SDK and CLI differ"):
        tw.every_route("source", program=BOX)
