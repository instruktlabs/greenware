"""A private fork keeps parent credit, reviewed values, files and the actual selected branch."""
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys

import greenware
import pytest

from greenware.bundle import history
from greenware.bundle.read import read_bundle
from greenware.ops.mcp import server
from helpers.three_ways import sdk
from test_save import finished, tree
from test_scene_collection import courtyard, saved


def good(op, **kwargs):
    result = sdk(op, **kwargs)
    assert "error" not in result, result
    return result


def _compare_parent_cameras(parent, child):
    from helpers.three_ways import three_ways

    base = good("picture", bundle=parent, clay=True, size=96, device="cpu")
    path = Path(base["cameras"])
    original = path.read_bytes()
    retry = sdk("picture", bundle=child, cameras=str(path), clay=True)
    assert retry["error"]["code"] == "BAD_CAMERAS"
    assert "--no-follow" in retry["error"]["next"]
    replay = three_ways("picture", bundle=child, cameras=str(path), clay=True, follow=False, device="cpu")
    assert replay["asset"] != base["asset"] and replay["clay"]
    assert any(base["asset"] in note and "remix" in note for note in replay["notes"])
    assert json.loads(Path(replay["cameras"]).read_bytes())["asset"] == replay["asset"]
    assert path.read_bytes() == original
    for before, after in zip(base["views"], replay["views"], strict=True):
        keys = ("eye", "target", "size", "up", "ortho_height", "fov_deg")
        assert all(before.get(k) == after.get(k) for k in keys)
    bad = json.loads(original)
    bad["asset"] = "unrelated"
    Path("other.json").write_text(json.dumps(bad))
    refusal = sdk("picture", bundle=child, cameras="other.json", follow=False)
    assert refusal["error"]["code"] == "BAD_CAMERAS"
    assert "--no-follow" not in refusal["error"]["next"]


def test_remix_can_reuse_fixed_parent_views_for_a_shape_comparison(workspace):
    parent = greenware.save(**finished(.65))
    fork = good("remix", revision=parent.revision, name="courier", trust=True)
    child = good("build", program=fork["program"], params={"width": .4})
    _compare_parent_cameras("out/box", child["bundle"])


def test_scene_remix_can_reuse_the_original_orbit(courtyard):
    parent = saved(courtyard)
    fork = good("remix", revision=parent["revision"], name="plaza", trust=True)
    child = good("build", program=fork["program"], params={"space": 4})
    _compare_parent_cameras(courtyard["bundle"], child["bundle"])
    cameras = Path(courtyard["bundle"], "pictures/clay.cameras.json")
    for option in ("attachments", "colliders", "attachment_labels", "attachment_facing"):
        altered = json.loads(cameras.read_bytes())
        if option in ("attachments", "colliders"):
            altered["layout"]["overlays"] = [option]
        else:
            v = altered["views"][0]
            v["ask"][option] = v[option] = ["tip"] if option == "attachment_labels" else "tip"
        Path("asset-only.json").write_text(json.dumps(altered))
        for folder in (courtyard["bundle"], child["bundle"]):
            refused = sdk("picture", bundle=folder, cameras="asset-only.json", follow=False, name="unsafe")
            assert refused["error"]["code"] == "BAD_CAMERAS"
            assert "scene" in refused["error"]["message"] and "orbit" in refused["error"]["next"]
            assert not Path(folder, "pictures/unsafe.png").exists()


def through_cli(revision, name, *, trust=False):
    command = [sys.executable, "-m", "greenware", "remix", "--revision", revision, "--name", name, "--json"]
    if trust:
        command.append("--trust")
    result = subprocess.run(command, capture_output=True, encoding="utf8", timeout=90)
    assert result.returncode == 0, (result.stdout, result.stderr)
    return json.loads(result.stdout)


def test_inspection_does_not_run_or_publish_and_never_replaces_a_folder(workspace):
    review = greenware.save(**finished(.65))
    before = tree(".greenware/collection")
    args = dict(revision=review.revision, name="baggage")
    peek = good("remix", **args)
    assert not peek["copied"] and not Path(peek["program"]).parent.exists()
    assert peek["authors"] == review.authors and peek["licence"] == review.licence
    assert peek["source"] == review.source and "greenware" in peek["imports"]
    assert through_cli(**args) == peek
    copied = through_cli(**args, trust=True)
    assert copied["copied"] and copied["program"] == peek["program"]
    program = Path(copied["program"])
    assert program.parts == ("programs", "baggage", "baggage.gw.py")
    assert program.is_file() and not Path("out/baggage").exists()
    program.write_text("# a local change")
    assert sdk("remix", **args, trust=True)["error"]["code"] == "DESTINATION_EXISTS"
    assert program.read_text() == "# a local change"
    assert before == tree(".greenware/collection")


def test_remixing_outside_a_workspace_warns_while_the_earlier_source_is_still_available(workspace, monkeypatch):
    # A checkout that saved a model can have a collection without a workspace marker.
    review = greenware.save(**finished(.65))
    collection = str(Path(".greenware/collection").resolve())
    free = workspace / "standalone"
    free.mkdir()
    monkeypatch.chdir(free)
    args = dict(revision=review.revision, name="overlook", collection=collection)
    preview = good("remix", **args)
    assert "greenware init" in preview["history_note"]
    assert not Path(preview["program"]).exists()
    copied = good("remix", **args, trust=True)
    assert "earlier" in copied["history_note"]
    built = good("build", program=copied["program"])
    refused = sdk("export", bundle=built["bundle"], history=True, out="with_sources")
    assert refused["error"]["code"] == "HISTORY_UNAVAILABLE"
    assert "greenware init" in refused["error"]["next"] and "remix" in refused["error"]["next"]
    assert not Path("with_sources").exists() and not Path(".greenware/revisions").exists()
    good("export", bundle=built["bundle"], out="ledger_only")
    greenware.init(path="studio")
    monkeypatch.chdir("studio")
    child = good("remix", **args, trust=True)
    assert "history_note" not in child
    rebuilt = good("build", program=child["program"])
    assert good("export", bundle=rebuilt["bundle"], history=True, out="complete")["history_sources"] == [review.source]


def test_a_remix_cannot_be_started_through_the_automatic_tools():
    from fastmcp import Client

    async def check():
        for choice in (False, True):
            async with Client(server(collection=choice)) as client:
                assert "remix" not in {tool.name for tool in await client.list_tools()}
                resources = {str(r.uri) for r in await client.list_resources()}
                assert ("greenware://skills/greenware-remix-asset" in resources) == choice
                assert ("skill://greenware-remix-asset/SKILL.md" in resources) == choice
    asyncio.run(check())


@pytest.mark.parametrize("name", ["box", "BoX", "foo/bar", ".", "../walk", "a.b", "COM1", "nul"])
def test_a_fork_needs_a_new_portable_name(workspace, name):
    review = greenware.save(**finished())
    assert sdk("remix", revision=review.revision, name=name, trust=True)["error"]["code"] == "BAD_ARGUMENT"


def test_a_renamed_child_and_its_edits_rebuild_and_ship_all_parent_credit(workspace):
    Path(".greenware").mkdir(exist_ok=True)
    Path(".greenware/workspace.json").write_text('{"greenware":"workspace-1","name":"desk"}')
    parent = greenware.save(**finished(.65))
    good("fetch", revision=parent.revision, out="inbox/box")
    a = good("remix", revision=parent.revision, name="courier", trust=True)
    built = good("build", program=a["program"])
    root = Path(built["bundle"])
    assert root.name == "courier" and built["source"] != parent.source
    author = read_bundle(root)
    assert json.loads((root / "courier.parts.json").read_bytes())["params"]["width"] == .65
    assert author.history[-1]["parent"] == parent.source
    assert author.history[0]["fingerprint"] == parent.fingerprint
    assert author.sidecar["remixed_from"] == history.parents(author.history)
    assert author.sidecar["remixed_from"][0]["authors"] == parent.authors
    assert good("check", bundle=str(root))["ok"]
    assert good("first_look", bundle=str(root), out="proof")["fingerprint"] == built["fingerprint"]
    changed = good("edit", program=a["program"], base=built["source"],
                   replacements=[{"old": "p.width", "new": "p.width * .75"}])
    assert changed["source"] != built["source"]
    after = read_bundle(root)
    assert [r["source"] for r in after.history] == [parent.source, built["source"], changed["source"]]
    assert good("build", program=a["program"])["fingerprint"] == changed["fingerprint"]
    assert read_bundle(root).history == after.history
    saved_again = good("save", bundle=str(root), generation=after.generation, authors=["Second"], licence="CC0-1.0")
    next_one = good("remix", revision=saved_again["revision"], name="scenery", trust=True)
    second = good("build", program=next_one["program"], params={"width": .51})
    copy = good("export", bundle=second["bundle"], out="ship", runtime=True)
    game = read_bundle(Path(copy["bundle"]), runtime=True)
    assert [r["asset"] for r in game.history] == ["box", "courier", "courier", "scenery"]
    assert [r["authors"] for r in game.sidecar["remixed_from"]] == [parent.authors, ["Second"]]
    assert not list(Path("ship").rglob("*.py")) and not list(Path("ship").rglob("*remix*.json"))
    assert len(good("export", bundle=second["bundle"], out="authors", history=True)["history_sources"]) == 3
    assert good("check", bundle="authors", trust=True)["ok"]


def test_changing_or_losing_the_parent_record_cannot_produce_a_new_root(workspace):
    saved = greenware.save(**finished())
    result = good("remix", revision=saved.revision, name="my_box", trust=True)
    built = good("build", program=result["program"])
    before = tree(built["bundle"])
    member, = Path(result["program"]).parent.glob("remix-*.json")
    member.write_text("{}")
    assert "error" in sdk("build", program=result["program"])
    member.unlink()
    assert "error" in sdk("build", program=result["program"])
    assert tree(built["bundle"]) == before


def test_actual_reviewed_inputs_are_used_and_only_the_separate_build_runs_them(workspace):
    base = Path("programs/pendant.gw.py")
    base.write_text("""from greenware import Asset, box, declare
from palette import finish
from pathlib import Path
PARAMS = {"width": declare.number(.4, .1, .8)}

def build(p):
    Path("ran-marker").write_text("ran")
    a = Asset("pendant")
    a.material("paint", base_color=finish)
    a.part(box(p.width, .3, .25), material="paint", group="plinth")
    return a
""")
    base.with_name("palette.py").write_text("finish = '#f66c44'", encoding="utf-8-sig")
    built = good("build", program=str(base), params={"width": .6}, merge="group")
    for marker in Path(".").rglob("ran-marker"):
        marker.unlink()
    review = saved(built)
    root = Path(review["collection"]) / review["revision"][:2] / review["revision"] / "pendant"
    (root / "unlisted.py").write_text("raise AssertionError")
    result = good("remix", revision=review["revision"], name="pendant_two", trust=True)
    target = Path(result["program"])
    assert not list(Path(".").rglob("ran-marker"))
    assert "palette" in result["imports"] and target.with_name("palette.py").is_file()
    assert not target.with_name("unlisted.py").exists() and result["merge"] == "group"
    built = good("build", program=str(target), merge=result["merge"])
    side = read_bundle(Path(built["bundle"])).sidecar
    assert side["params"]["width"]["value"] == .6 and side["merge"] == "group"
    assert sdk("build", program=str(target), params={"width": 1})["error"]["code"] == "BAD_PARAM"


def test_a_new_scene_carries_each_placed_variants_lineage_across_folders(courtyard):
    review = saved(courtyard)
    original = Path(courtyard["bundle"])
    initial = tree(original)
    fork = good("remix", revision=review["revision"], name="plaza", trust=True)
    assert fork["program"].endswith("/plaza.scene.gw.py") and fork["kind"] == "scene"
    assert Path(fork["program"]).with_name("racks").joinpath("seat.gw.py").is_file()
    shutil.rmtree(Path("programs/racks"))
    a = good("build", program=fork["program"], params={"space": 4})
    side = json.loads(Path(a["bundle"], "plaza.scene.gw.json").read_bytes())
    assert side["remixed_from"][0]["source"] == review["source"]
    assert good("check", bundle=a["bundle"])["ok"]
    assert tree(original) == initial
    saved_copy = saved(a)
    ship = good("export", revision=saved_copy["revision"], out="game", runtime=True)
    game = json.loads(Path(ship["bundle"], "plaza.scene.gw.json").read_bytes())
    assert [row["asset"] for row in game["lineage"]] == ["square", "plaza"]
    assert game["lineage"][0]["authors"] == ["Studio"] and len(game["assets"]) == 2
    assert all(row["lineage"][-1]["source"] == row["source"] for row in game["assets"])
    assert good("export", bundle=a["bundle"], out="portable", history=True)["history_sources"] == [review["source"]]
    assert good("check", bundle="portable", trust=True)["ok"]


@pytest.mark.parametrize("path", ["programs/crate.gw.py", "programs/CrAtE.scene.gw.py", "out/CRATE"])
def test_a_flat_program_or_an_existing_output_owns_the_name(workspace, path):
    parent = greenware.save(**finished())
    if path != "programs/crate.gw.py":
        # Distinguish each collision in its own workspace.
        Path("programs/crate.gw.py").rename("programs/kit.gw.py")
        if path.startswith("out"):
            Path(path).mkdir()
            Path(path, "custom.txt").write_text("keep")
        else:
            Path(path).write_text("keep")
    before = tree("programs"), tree("out")
    for trust in (False, True):
        refused = sdk("remix", revision=parent.revision, name="crate", trust=trust)
        assert refused["error"]["code"] == "DESTINATION_EXISTS"
    assert (tree("programs"), tree("out")) == before


def test_an_intervening_build_keeps_its_folder_and_a_lost_footer_cannot_drop_credit(workspace):
    parent = greenware.save(**finished())
    child = good("remix", revision=parent.revision, name="orchard", trust=True)
    original = Path("programs/box.gw.py").read_text().replace('Asset("box")', 'Asset("orchard")')
    Path("other").mkdir()
    Path("other/orchard.gw.py").write_text(original)
    built = good("build", program="other/orchard.gw.py")
    before = tree(built["bundle"])
    assert sdk("build", program=child["program"])["error"]["code"] == "DESTINATION_EXISTS"
    assert tree(built["bundle"]) == before
    copy = good("build", program=child["program"], out="alternate")
    before = tree(copy["bundle"])
    Path(child["program"]).write_text(original)
    assert sdk("build", program=child["program"], out="alternate")["error"]["code"] == "BAD_REMIX"
    assert sdk("build", program="other/orchard.gw.py", out="alternate")["error"]["code"] == "BAD_REMIX"
    assert tree(copy["bundle"]) == before


def test_a_saved_author_delivery_cannot_be_relicensed_at_the_destination(workspace):
    parent = greenware.save(**finished())
    copy = good("export", revision=parent.revision, out="authors")
    opts = {"bundle": "authors", "generation": copy["bundle_generation"]}
    assert sdk("save", **opts, licence="other")["error"]["code"] == "BAD_ARGUMENT"
    saved_again = good("save", **opts)
    assert saved_again["authors"] == parent.authors and saved_again["licence"] == parent.licence


def forward(first, last, monkeypatch):
    received = good("export", bundle=last["bundle"], out="recipient/inbox", history=True)
    assert received["history_sources"] == [first["source"]]
    monkeypatch.chdir("recipient")
    Path(".greenware").mkdir()
    Path(".greenware/workspace.json").write_text('{"greenware":"workspace-1","name":"reader"}')
    review = good("save", bundle="inbox", generation=received["bundle_generation"])
    result = good("remix", revision=review["revision"], name="orchard", trust=True)
    copy = good("build", program=result["program"])
    outgoing = good("export", bundle=copy["bundle"], out="new", history=True)
    assert outgoing["history_sources"] == [first["source"], last["source"]]
    assert tree(Path("new/history") / first["source"]) == tree(Path("inbox/history") / first["source"])
    assert good("check", bundle="new", trust=True)["ok"]


def test_a_second_workspace_can_forward_all_received_asset_sources(workspace, monkeypatch):
    from test_export import reviewed

    forward(*reviewed(workspace), monkeypatch)


def test_a_second_workspace_can_forward_all_received_scene_sources(courtyard, monkeypatch):
    from test_scene_collection import revise

    forward(courtyard, revise(courtyard), monkeypatch)


def test_forwarding_a_remixed_scene_retains_the_placed_assets_own_earlier_sources(courtyard, monkeypatch):
    from test_scene_collection import ENTRY

    seat = "programs/racks/seat.gw.py"
    first = good("build", program=seat)
    good("edit", program=seat, base=first["source"],
         replacements=[{"old": "#a46746", "new": "#27765c"}])
    scene = good("build", program=ENTRY)
    delivery = good("export", bundle=scene["bundle"], out="recipient/inbox", history=True)
    monkeypatch.chdir("recipient")
    Path(".greenware").mkdir()
    Path(".greenware/workspace.json").write_text('{"greenware":"workspace-1","name":"joiner"}')
    received = good("save", bundle="inbox", generation=delivery["bundle_generation"])
    proposed = good("remix", revision=received["revision"], name="garden")
    assert not proposed["copied"] and not (Path(".greenware/revisions") / first["source"]).exists()
    remix = good("remix", revision=received["revision"], name="garden", trust=True)
    made = good("build", program=remix["program"])
    good("export", bundle=made["bundle"], out="forward", history=True)
    folder = Path("assets/seat/history") / first["source"]
    original = tree("inbox" / folder)
    assert "seat.gw.py" in original and tree("forward" / folder) == original
    assert good("check", bundle="forward", trust=True)["ok"]
    good("export", bundle=made["bundle"], out="private")
    assert not (Path("private") / folder).exists()


def test_source_shows_the_remix_defaults_before_a_build_without_running_the_program(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    program = Path("watch.gw.py")
    program.write_text("""from greenware import declare
raise AssertionError("source must never run me")
PARAMS = {"width": declare.number(.4, .1, .8, unit="m"), "paint": declare.color("#da392d"),
          "tag": "first", "count": 2}
# greenware-remix """ + "a" * 64 + """
from greenware.run.remix import variant as _greenware_variant
PARAMS, build = _greenware_variant(build, globals().get('PARAMS'), 'bench',
                                   {'paint': '#efac32', 'width': .6, 'tag': 'second', 'old': 1})
# greenware-remix """ + "b" * 64 + """
from greenware.run.remix import variant as _greenware_variant
PARAMS, build = _greenware_variant(build, globals().get('PARAMS'), 'watch', {'width': .7})
""")
    reply = good("source", program=str(program), params=True)
    assert reply["params_read"].startswith("as written")
    width, paint, tag, count = reply["params"]
    assert width == {"name": "width", "default": .7, "kind": "number", "lowest": .1, "highest": .8, "unit": "m"}
    assert paint["default"] == "#efac32" and tag["default"] == "second" and count["default"] == 2
    assert all("value" not in item for item in reply["params"])


def test_source_does_not_claim_a_default_when_a_remix_selection_is_invalid(tmp_path):
    from greenware.ops.written import params_as_written

    program = """PARAMS = {'width': declare.number(.4, .1, .8)}
# greenware-remix """ + "a" * 64 + """
from greenware.run.remix import variant as _greenware_variant
PARAMS, build = _greenware_variant(build, globals().get('PARAMS'), 'other', {'width': .9})
"""
    row, = params_as_written(program, tmp_path)
    assert row["kind"] == "refused" and "range" in row["fault"] and "default" not in row
    row, = params_as_written(program.replace(".9", "get_width()"), tmp_path)
    assert row["kind"] == "unread" and "get_width" in row["written"] and "default" not in row
    for replacement in ("globals().get('PARAM')", "{}", "different_defaults"):
        changed = program.replace(".9", ".7").replace("globals().get('PARAMS')", replacement)
        row, = params_as_written(changed, tmp_path)
        assert row["kind"] == "unread" and "default" not in row
    row, = params_as_written(program.replace(".9", "9" * 318 + " + 1j"), tmp_path)
    assert row["kind"] == "unread" and "default" not in row
    row, = params_as_written(program + "\nPARAMS = {'height': 1.0}\n", tmp_path)
    assert row == {"name": "height", "kind": "plain", "default": 1.0}
