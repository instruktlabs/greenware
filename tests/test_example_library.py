"""Editable examples travel with the package. Searching and copying leave code inert."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from greenware import examples
from greenware.errors import GreenwareError
from greenware.ops.cli import main
from greenware.ops.table import load_all
from helpers.three_ways import every_route
from scripts import pack_examples as pack
from scripts import pack_search_model as search_model


def test_checked_workshops_match_exact_sources_and_copy_to_fresh_folders(tmp_path):
    catalog = json.loads((pack.ROOT / "examples/index.json").read_bytes())
    expected = pack.members()
    pack.verify(pack.ARCHIVE.read_bytes())
    assert pack.packed(expected) == pack.packed(dict(reversed(list(expected.items()))))
    assert set(expected) == {"index.json"} | {
        f"{folder}/{name}" for folder, names in catalog["workshops"].items() for name in names}
    assert all(k.endswith((".py", "/README.md")) for k in expected if k != "index.json")
    assert {row["entry"] for row in examples.search()} == {k for k in expected if k.endswith(".gw.py")}
    first = {}
    for row in examples.search():
        workshop = row["entry"].split("/")[0]
        assert row["kind"] == "example"
        assert row["tags"][0] == ("scene" if row["entry"].endswith(".scene.gw.py") else "asset")
        assert row["sha256"] == first.setdefault(workshop, row["sha256"])
        if (tmp_path / workshop).is_dir():
            assert (tmp_path / row["entry"]).is_file()
            continue
        path = examples.copy(row["id"], out=tmp_path)
        assert path == (tmp_path / row["entry"]).resolve()
        digest = sha256()
        for name in row["files"]:
            payload = (tmp_path / name).read_bytes()
            assert payload == expected[name]
            digest.update(name.encode() + b"\0" + payload + b"\0")
        assert digest.hexdigest() == row["sha256"]
    assert set(first) == set(catalog["workshops"])


def test_search_and_exact_contracts_through_sdk_cli_and_mcp(workspace):
    assert "examples" not in load_all(collection=True)
    found = every_route("discover", kind="example", query="marble lion", tag="sculpture")
    assert found["matches"][0]["id"] == "example:gallery/lion"
    detail = every_route("discover", ids=["example:gallery/lion", "api:material", "example:gallery/lin"])
    lion, material = detail["entries"]
    assert lion["contract"]["entry"] == "gallery/lion.gw.py"
    assert "gallery/statuary.py" in lion["contract"]["files"]
    assert "--copy example:gallery/lion" in lion["contract"]["copy"]
    assert material["id"] == "api:material"
    assert "example:gallery/lion" in detail["unknown"][0]["suggestions"]
    assert all(row["kind"] != "example" for row in every_route("discover", query="material")["matches"])


def test_categories_edits_and_optional_requirements():
    assert examples.search("WALK", tag="Character")[0]["id"] == "example:surveyor"
    assert examples.search("gallery/griffin.gw.py")[0]["id"] == "example:gallery/griffin"
    assert examples.search("Lions")[0]["id"] == "example:gallery/lion"
    assert examples.search("!!") == [] and examples.search("definitely_unknown") == []
    entries = {r["id"]: r for r in examples.search()}
    assert set(entries["example:aurora_pass/porter"]["requires"]) == {"skin", "node"}
    assert "solids" in entries["example:solid_edges/worklight"]["requires"]
    assert {"example:gallery/tides", "example:pumpvault", "example:berth"} <= {
        row["id"] for row in examples.search(tag="scene")}
    assert {"example:gallery/lion", "example:gallery/armillary", "example:gallery/griffin", "example:aurelian",
            "example:mark", "example:surveyor", "example:pipit", "example:trailstop/bench"} <= entries.keys()
    assert all(item["edit"] for item in entries.values())
    entries["example:gallery/lion"]["files"].clear()
    assert examples.search("lion")[0]["files"]


def test_everyday_words_find_the_example_a_person_means():
    for query, wanted in (("desert motorcycle", "example:dove/kestrel"), ("motorbike", "example:dove/kestrel"),
                          ("lorry", "example:saltline/truck"), ("waiter", "example:saltline/barista"),
                          ("skyscraper", "example:saltline/skyline"), ("cliff", "example:frostwater/cirque"),
                          ("seaside town", "example:saltline"), ("dockside crane", "example:saltline/crane"),
                          ("a person wearing clothes", "example:surveyor"), ("space ship", "example:aurelian")):
        found = [row["id"] for row in every_route("discover", kind="example", query=query, limit=8)["matches"]]
        assert wanted in found, (query, found)


def _found(query, **more):
    return every_route("discover", kind="example", query=query, **more)


def test_a_search_goes_by_meaning_when_no_example_holds_the_words():
    for query, wanted in (("automobile", "saltline/coupe"), ("creature", "gallery/griffin"),
                          ("something to ride", "dove/kestrel"), ("letterbox", "aurora_pass/postbox"),
                          ("sunshade", "saltline/roof_shade"), ("old rusty machine", "pumpvault/pump")):
        assert examples.search(query) == []
        result = _found(query)
        assert "example:" + wanted in [row["id"] for row in result["matches"]], query
        assert {row["match"] for row in result["matches"]} == {"meaning"} and "may not fit" in result["next"]
    # A tag still limits it, and an ordinary search never mixes in a guess.
    assert all("vehicle" in row["tags"] for row in _found("automobile", tag="vehicle")["matches"])
    assert all(row["kind"] != "example" for row in every_route("discover", query="automobile")["matches"])


def test_examples_that_hold_the_words_stay_first_and_related_ones_follow():
    bike = _found("bike")
    assert [row["match"] for row in bike["matches"]] == ["words"] + ["related"] * 4 and "related" in bike["next"]
    assert bike["matches"][0]["id"] == "example:dove/kestrel"
    assert {"example:saltline/coupe", "example:pipit"} <= {row["id"] for row in bike["matches"]}
    # Enough matches, an exact ID or title, and a plain listing add nothing.
    assert {row["match"] for row in _found("tree")["matches"]} == {"words"} and "next" not in _found("tree")
    for exact in ("example:gallery/griffin", "Carrara lion"):
        assert {row["match"] for row in _found(exact)["matches"]} == {"words"}
    assert _found("bike", limit=2)["matches"] == bike["matches"][:2]


def test_the_search_falls_back_to_words_without_its_vectors(monkeypatch):
    from greenware.examples import meaning

    monkeypatch.setattr(meaning, "_table", lambda: None)
    rows, note = examples.find("purple motorcycle")
    assert rows[0]["id"] == "example:dove/kestrel" and "'purple'" in note
    assert examples.find("automobile") == ([], None)
    assert [r["id"] for r in examples.find("bike")[0]] == ["example:dove/kestrel"]


def test_the_word_vectors_are_the_published_ones_with_their_license():
    packed = search_model.ARCHIVE.read_bytes()
    search_model.verify(packed)
    with ZipFile(BytesIO(packed)) as archive:
        assert "MIT License" in archive.read("LICENSE.txt").decode()


def test_the_command_takes_plain_words(capsys):
    def said(*words):
        code = main(["examples", *words])
        return code, capsys.readouterr().out

    assert said("list") == said() and said()[0] == 0
    assert said("desert", "motorcycle") == said("--query", "desert motorcycle")
    assert said("lion", "--json") == said("--query", "lion", "--json")
    assert main(["examples", "lion", "--copy", "example:gallery/lion"]) != 0
    assert "greenware examples --help" in "".join(capsys.readouterr())


def test_command_line_copies_without_replacing_local_work(tmp_path, capsys):
    programs = tmp_path / "my work" / "programs"
    programs.mkdir(parents=True)
    assert main(["examples", "--query", "bench", "--tag", "starter", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)["entries"]
    assert found[0]["id"] == "example:trailstop/bench"
    args = ["examples", "--copy", found[0]["id"], "--out", str(programs), "--json"]
    assert main(args) == 0
    result = Path(json.loads(capsys.readouterr().out)["program"])
    assert result == (programs / "trailstop/bench.gw.py").resolve()
    result.write_text("local change", encoding="utf-8")
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out)["error"]["next"]
    assert result.read_text(encoding="utf-8") == "local change"
    assert examples.copy(found[0]["id"], out=tmp_path / "second").read_text(encoding="utf-8") != "local change"
    for options in (["--out", str(programs)], ["--copy", found[0]["id"]], [*args[1:-1], "--tag", "scene"]):
        assert main(["examples", *options, "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["error"]["code"] == "BAD_ARGUMENT"


def test_unknown_id_and_file_in_the_way_leave_destination_alone(tmp_path):
    out = tmp_path / "empty"
    with pytest.raises(GreenwareError):
        examples.copy("../gallery/lion", out=out)
    assert not out.exists()
    out.mkdir()
    (out / "gallery").write_bytes(b"keep")
    with pytest.raises(GreenwareError):
        examples.copy("example:gallery/tides", out=out)
    assert (out / "gallery").read_bytes() == b"keep"


def test_source_allowlist_and_changed_archive_are_checked(tmp_path):
    base = tmp_path / "examples"
    workshop = base / "demo"
    workshop.mkdir(parents=True)
    (workshop / "start.gw.py").write_bytes(b'raise RuntimeError("do not run")\r\n')
    (workshop / "local.py").write_bytes(b"ignored")
    row = dict(id="example:demo", tags=["asset"], title="Start", description="Try a program.",
               entry="demo/start.gw.py", edit="Change the finish.")
    index = dict(schema=1, workshops={"demo": ["start.gw.py"]}, examples=[row])
    (base / "index.json").write_text(json.dumps(index))
    payload = pack.members(tmp_path)
    assert set(payload) == {"index.json", "demo/start.gw.py"}
    assert b"\r" not in payload["demo/start.gw.py"]
    for source in ({"index.json": payload["index.json"]}, {**payload, "demo/start.gw.py": b"changed"},
                   {**payload, "demo/folder.py": b"extra"}):
        with pytest.raises(ValueError):
            pack.verify(pack.packed(source), tmp_path)
    for unsafe in ("../other.py", r"..\other.py", "program.glb", "game.exe", "captures.jpg", ".env"):
        index["workshops"]["demo"] = sorted(["start.gw.py", unsafe])
        (base / "index.json").write_text(json.dumps(index))
        with pytest.raises(ValueError):
            pack.members(tmp_path)


def test_search_and_copy_never_execute_embedded_source(monkeypatch, tmp_path):
    def fake(row_path, contents, digest):
        index = {"schema": 1, "examples": [{"entry": "safe/no.gw.py", "id": "example:safe",
                 "title": "Do not execute", "tags": ["asset"], "edit": "Never run it.", "description": "Trap."}],
                 "workshops": {"safe": {"files": [row_path], "sha256": digest}}}
        data = pack.packed({"index.json": json.dumps(index).encode(), row_path: contents})
        monkeypatch.setattr(examples, "_bundle", lambda: ZipFile(BytesIO(data)))

    content = b"raise RuntimeError('an example ran unexpectedly')"
    member = "safe/no.gw.py"
    digest = sha256(member.encode() + b"\0" + content + b"\0").hexdigest()
    for path, raw in (("safe/../outside.py", content), (member, b"tampered")):
        fake(path, raw, digest)
        with pytest.raises(GreenwareError):
            examples.copy("example:safe", out=tmp_path / "output")
        assert not (tmp_path / "output").exists()
    fake(member, content, digest)
    assert examples.search("trap")[0]["entry"] == member
    assert examples.copy("example:safe", out=tmp_path).read_bytes() == content


def test_purpose_filters_distinguish_finished_work_and_focused_examples(workspace, capsys):
    from collections import Counter

    entries = examples.search()
    purposes = {"showcase", "technique", "component"}
    assert all(len(set(row["tags"]) & purposes) == 1 and row["purpose"] in row["tags"] for row in entries)
    featured = examples.search(tag="showcase")
    assert {"example:gallery/tides", "example:berth", "example:aurelian", "example:pumpvault", "example:saltline",
            "example:saltline/redline", "example:saltline/afterglow", "example:dove", "example:bane"} == {row["id"] for row in featured}
    assert entries[:len(featured)] == featured
    assert Counter(x["purpose"] for x in entries).keys() == purposes
    assert examples.search("lion", tag="component")[0]["id"] == "example:gallery/lion"
    assert examples.search("walk", tag="technique")[0]["id"] == "example:surveyor"
    assert not examples.search("surveyor", tag="showcase")
    assert examples.search("pioneer", tag="technique")[0]["id"] == "example:frostwater/pioneer"
    assert not examples.search("pioneer", tag="component")
    assert main(["examples"]) == 0
    plain = capsys.readouterr().out
    assert "Showcase" in plain and "Technique" in plain and "--tag component" in plain
    assert "example:gallery/lion" not in plain
    result = every_route("discover", kind="example", tag="showcase")
    assert [x["id"] for x in result["matches"]] == [x["id"] for x in featured]
    assert all(x["purpose"] == "showcase" for x in result["matches"])
    detail = every_route("discover", ids=["example:surveyor"])
    assert detail["entries"][0]["contract"]["purpose"] == "technique"


def test_a_plain_search_finds_an_example_by_name_without_displacing_api_answers():
    for query, wanted in (("lion", "example:gallery/lion"), ("spaceship", "example:aurelian"),
                          ("dove wash", "example:dove")):
        result = every_route("discover", query=query)
        assert result["matches"][0]["id"] == wanted
        assert "greenware examples --copy" in result["next"]
    mixed = [row["kind"] for row in every_route("discover", query="joshua tree")["matches"]]
    assert mixed[0] != "example" and mixed[-1] == "example"
    # A kind or API by that name still answers alone, and a filtered search keeps its filter.
    assert all(row["kind"] != "example" for row in every_route("discover", query="hinge")["matches"])
    assert every_route("discover", query="lion", kind="api")["matches"] == []


def test_an_agent_reads_example_code_on_every_route():
    lion = every_route("source", program="example:gallery/lion")
    assert lion["excerpts"][0]["text"].splitlines() == (
        pack.ROOT / "examples/gallery/lion.gw.py").read_text(encoding="utf-8").splitlines()
    assert lion["program"] == "example:gallery/lion.gw.py" and lion["source"] is None and not lion["truncated"]
    assert lion["example"] == "greenware examples --copy example:gallery/lion --out programs"
    helper = every_route("source", program="example:gallery/statuary.py", find="def ", around=0)
    assert helper["matches"] > 1 and all("def " in e["text"] for e in helper["excerpts"])
    assert every_route("source", program="example:gallery/README.md")["lines"] > 5
    params = every_route("source", program="example:trailstop/bench", params=True)
    assert "width" in [row["name"] for row in params["params"]] and params["excerpts"] == []
    contract = every_route("discover", ids=["example:gallery/lion"])["entries"][0]["contract"]
    assert "source(program='example:gallery/lion')" in contract["read"]


def test_every_packaged_file_can_be_read_by_its_path():
    for name in {name for row in examples.search() for name in row["files"]}:
        path, text, row = examples.read("example:" + name)
        assert path == name and name in row["files"] and text


@pytest.mark.parametrize("kw", [
    {"program": "example:gallery/lin"}, {"program": "example:"}, {"program": "example:../pyproject.toml"},
    {"program": "example:index.json"}, {"program": "example:gallery/../../secrets.py"},
    {"program": "example:gallery/lion", "history": True}, {"program": "example:gallery/statuary.py", "params": True}])
def test_reading_stays_inside_the_library_and_says_what_to_do(kw):
    from greenware import source

    with pytest.raises(GreenwareError) as refused:
        source(**kw)
    assert refused.value.code == "BAD_ARGUMENT" and refused.value.next


def test_fan_art_says_so_wherever_it_is_offered():
    """Bane is a packaged example with no license claimed. The title, tag, note and README each say what he is."""
    row = examples.search("bane")[0]
    assert "fan art" in row["title"] and "fan-art" in row["tags"] and "No license is claimed" in row["note"]
    assert [r["id"] for r in examples.search(tag="fan-art")] == ["example:bane"]
    assert _found("villain")["matches"][0]["id"] == "example:bane"
    readme = every_route("source", program="example:bane/README.md")["excerpts"][0]["text"]
    assert "fan art of a third-party character" in readme and "claims no license" in readme
