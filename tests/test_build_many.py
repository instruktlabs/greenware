"""`build_many`: a list of programs in one call. Each is what a build of it alone gives, and one refusal does not stop
the rest."""
from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest

from helpers.three_ways import _strip, every_route, sdk

HEAD = "from greenware import Asset, box\n\n\ndef build(p):\n"


def write(path: str, size: float = 1.0, more: str = "") -> str:
    """A program of one box, named after its file."""
    name = Path(path).name.removesuffix(".gw.py")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(f"{HEAD}{more}    a = Asset({name!r})\n"
                          f"    a.part(box({size}, 1, 1), group='body', material='wood')\n    return a\n",
                          encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def props(workspace):
    """Three small programs in a folder of their own."""
    return [write(f"programs/props/{name}.gw.py", size) for name, size in (("anvil", 1), ("barrel", 2), ("cask", 3))]


def many(**kw) -> dict:
    return _strip(sdk("build_many", **{"pictures": False, **kw}))


def statuses(answer: dict) -> list[str]:
    assert "error" not in answer, answer
    return [row["status"] for row in answer["programs"]]


def files(folder) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def stamps(folder) -> dict[str, int]:
    return {p.as_posix(): p.stat().st_mtime_ns for p in Path(folder).rglob("*") if p.is_file()}


@pytest.fixture
def runs(monkeypatch):
    """The programs that ran, and the most at one time."""
    from greenware.run import native

    real, lock, seen = native.run_program, threading.Lock(), {"names": [], "now": 0, "most": 0}

    def run(path, *args, **kw):
        with lock:
            seen["names"].append(path.name)
            seen["now"] += 1
            seen["most"] = max(seen["most"], seen["now"])
        try:
            return real(path, *args, **kw)
        finally:
            with lock:
                seen["now"] -= 1

    monkeypatch.setattr(native, "run_program", run)
    return seen


# --- what it builds -----------------------------------------------------------------------------------------------


def test_every_route_gives_one_answer_with_a_refusal_among_good_programs(props):
    broken = write("programs/broken.gw.py", more="    raise ValueError('no such plank')\n")
    asked = [props[2], "programs/missing.gw.py", props[0], broken, props[1]]
    clean = lambda: shutil.rmtree("out", ignore_errors=True)  # noqa: E731
    answer = every_route("build_many", before=clean, programs=asked, pictures=False)
    assert [row["program"] for row in answer["programs"]] == asked  # in the order asked
    assert statuses(answer) == ["built", "refused", "built", "refused", "built"]
    assert answer["ok"] is False and (answer["built"], answer["unchanged"], answer["refused"]) == (3, 0, 2)
    assert [row.get("bundle") for row in answer["programs"]] == ["out/cask", None, "out/anvil", None, "out/barrel"]
    for row in (answer["programs"][1], answer["programs"][3]):
        assert row["error"] == sdk("build", program=row["program"], pictures=False)["error"]
    again = every_route("build_many", programs=asked, pictures=False)
    assert statuses(again) == ["unchanged", "refused", "unchanged", "refused", "unchanged"]
    assert every_route("build_many", programs=props, pictures=False)["ok"] is True


def test_each_bundle_holds_the_bytes_a_build_of_it_alone_writes(workspace):
    asked = ["programs/box.gw.py", "programs/crate.gw.py"]
    assert statuses(many(programs=asked, out="many", pictures=True)) == ["built", "built"]
    for program in asked:
        alone = sdk("build", program=program, out="alone")
        name = alone["asset"]
        assert "sheet.png" in files(f"many/{name}")
        assert files(f"many/{name}") == files(f"alone/{name}")
        assert sdk("check", bundle=f"many/{name}")["ok"] is True
    # What a build of each alone wrote is unchanged for a list, and the other way round.
    assert statuses(many(programs=asked, out="alone", pictures=True)) == ["unchanged", "unchanged"]


def test_merge_by_group_reaches_every_program(props):
    assert statuses(many(programs=props[:1], merge="group")) == ["built"]
    alone = sdk("build", program=props[0], out="alone", merge="group", pictures=False)
    assert files("out/anvil") == files(alone["bundle"])
    assert many(programs=props, merge="colour")["error"]["code"] == "BAD_ARGUMENT"


def test_a_scene_in_the_list_is_built_as_a_build_of_it_is(props):
    Path("programs/yard.scene.gw.py").write_text(
        "from greenware import Scene\n\n\ndef build(p):\n    yard = Scene('yard')\n"
        "    yard.place(yard.asset('props/anvil.gw.py'), at=(0, 0, 0))\n    return yard\n",
        encoding="utf-8", newline="\n")
    asked = ["programs/yard.scene.gw.py", props[1]]
    assert statuses(many(programs=asked)) == ["built", "built"]
    alone = sdk("build", program=asked[0], out="alone", pictures=False)
    assert files("out/yard") == files(alone["bundle"])
    assert statuses(many(programs=asked)) == ["built", "unchanged"]  # a scene is always built


def test_a_missed_target_is_the_same_refusal_and_keeps_the_last_good_bundle(props):
    assert many(programs=props)["ok"] is True
    good = files("out/barrel")
    write(props[1], 2, "")
    text = Path(props[1]).read_text(encoding="utf-8")
    Path(props[1]).write_text(text.replace("    return a", "    a.targets(triangles={0: 2})\n    return a"),
                              encoding="utf-8", newline="\n")
    answer = many(programs=props)
    assert statuses(answer) == ["unchanged", "refused", "unchanged"]
    error = answer["programs"][1]["error"]
    assert error["code"] == "TARGET_FAILED" and error == sdk("build", program=props[1], pictures=False)["error"]
    assert files("out/barrel") == good and Path("out/barrel.failed").is_dir()
    # Put right, it is built once more, and the folder of the failed try goes as a build clears it.
    Path(props[1]).write_text(text, encoding="utf-8", newline="\n")
    assert statuses(many(programs=props)) == ["unchanged", "built", "unchanged"]
    assert files("out/barrel") == good and not Path("out/barrel.failed").exists()


# --- unchanged programs -------------------------------------------------------------------------------------------


def test_unchanged_programs_are_neither_drawn_nor_written(props, monkeypatch):
    from greenware.ops import build as module

    assert many(programs=props)["built"] == 3
    before = stamps("out")
    write(props[1], 2.5)
    drawn, real = [], module.draw_asset

    def draw(made, *args, **kw):
        drawn.append(made.record.asset)
        return real(made, *args, **kw)

    monkeypatch.setattr(module, "draw_asset", draw)
    answer = many(programs=props)
    assert statuses(answer) == ["unchanged", "built", "unchanged"] and drawn == ["barrel"]
    assert "warnings" not in answer["programs"][0] and answer["programs"][1]["warnings"] == 0
    after = stamps("out")
    assert {name for name in after if after[name] != before.get(name)} <= {n for n in after if "/barrel/" in n}


def _damage():
    path = Path("out/anvil/anvil.glb")
    path.write_bytes(path.read_bytes()[:-1] + b"?")


@pytest.mark.parametrize("spoil", [
    _damage, lambda: Path("out/anvil/anvil.parts.json").unlink(), lambda: Path("out/anvil/anvil.files.json").unlink(),
    lambda: Path("out/anvil/anvil.history.json").write_text("{}", encoding="utf-8"),
    lambda: shutil.rmtree("out/anvil")], ids=["a changed level", "no record", "no file list", "history", "gone"])
def test_a_folder_that_does_not_hold_the_build_is_built_again(props, spoil):
    assert many(programs=props)["built"] == 3
    good = files("out/anvil")
    spoil()
    assert statuses(many(programs=props)) == ["built", "unchanged", "unchanged"]
    assert files("out/anvil") == good


def test_other_settings_are_not_unchanged(workspace):
    asked = ["programs/box.gw.py"]
    assert statuses(many(programs=asked)) == ["built"]
    assert statuses(many(programs=asked, pictures=True)) == ["built"]
    assert statuses(many(programs=asked, pictures=True)) == ["unchanged"]
    assert statuses(many(programs=asked)) == ["built"]  # as a build without pictures leaves none
    assert not Path("out/box/sheet.png").exists()
    assert statuses(many(programs=asked, merge="group")) == ["built"]
    sdk("build", program=asked[0], params={"width": 0.9}, merge="group", pictures=False)
    assert statuses(many(programs=asked, merge="group")) == ["built"]  # back to the program's own defaults


def test_a_program_that_reads_what_it_does_not_declare_is_judged_on_what_it_made(workspace):
    size = Path("size.txt").resolve()
    size.write_text("1", encoding="utf-8")
    program = write("programs/reader.gw.py", more=f"    width = float(open({size.as_posix()!r}).read())\n")
    text = Path(program).read_text(encoding="utf-8").replace("box(1.0,", "box(width,")
    Path(program).write_text(text, encoding="utf-8", newline="\n")
    assert statuses(many(programs=[program])) == ["built"]
    assert statuses(many(programs=[program])) == ["unchanged"]
    size.write_text("2", encoding="utf-8")
    assert statuses(many(programs=[program])) == ["built"]
    assert files("out/reader") == files(sdk("build", program=program, out="alone", pictures=False)["bundle"])


def test_a_workspace_keeps_a_revision_of_each_and_an_edit_s_history(props):
    Path(".greenware").mkdir()
    Path(".greenware/workspace.json").write_text('{"greenware": "workspace-1", "name": "t"}\n', encoding="utf-8")
    assert many(programs=props)["built"] == 3
    kept = lambda: sorted(p.name for p in Path(".greenware/revisions").iterdir() if len(p.name) == 64)  # noqa: E731
    first = kept()
    assert len(first) == 3
    base = sdk("build", program=props[0], pictures=False)["source"]
    edited = sdk("edit", program=props[0], base=base, replacements=[{"old": "box(1,", "new": "box(1.5,"}])
    assert "error" not in edited, edited
    ledger = Path("out/anvil/anvil.history.json").read_bytes()
    assert statuses(many(programs=props[:1], pictures=True)) == ["unchanged"]  # an edit draws its sheet
    assert statuses(many(programs=props[1:])) == ["unchanged"] * 2
    assert Path("out/anvil/anvil.history.json").read_bytes() == ledger and len(kept()) == 4
    # A bundle that is already there is a build of this workspace, so its revision is kept if it was lost.
    shutil.rmtree(".greenware/revisions")
    assert statuses(many(programs=props[1:])) == ["unchanged"] * 2
    assert len(kept()) == 2 and set(kept()) <= set(first)


# --- running side by side -----------------------------------------------------------------------------------------


def test_the_order_asked_is_kept_whichever_finishes_first(props, runs, monkeypatch):
    monkeypatch.setenv("GREENWARE_SCENE_JOBS", "2")
    slow = write("programs/props/slow.gw.py", 4, "    import time\n    time.sleep(1)\n")
    asked = [slow, *props]
    answer = many(programs=asked)
    assert answer["ok"] is True and [row["program"] for row in answer["programs"]] == asked
    assert runs["most"] == 2 and sorted(runs["names"]) == sorted(Path(p).name for p in asked)
    for row in answer["programs"]:
        alone = sdk("build", program=row["program"], out="alone", pictures=False)
        assert files(row["bundle"]) == files(alone["bundle"])


def test_a_refusal_side_by_side_does_not_stop_the_rest(props, monkeypatch):
    monkeypatch.setenv("GREENWARE_SCENE_JOBS", "3")
    broken = write("programs/broken.gw.py", more="    raise ValueError('no such plank')\n")
    assert statuses(many(programs=[broken, *props])) == ["refused", "built", "built", "built"]


def test_one_at_a_time_unless_asked(props, runs):
    assert many(programs=props)["ok"] is True
    assert runs["most"] == 1 and runs["names"] == ["anvil.gw.py", "barrel.gw.py", "cask.gw.py"]


def test_the_scene_s_limit_on_programs_at_once_holds(props, runs, monkeypatch):
    monkeypatch.setenv("GREENWARE_SCENE_JOBS", "5")
    error = many(programs=props)["error"]
    assert error["code"] == "BAD_ARGUMENT" and "one to four" in error["message"]
    assert "GREENWARE_SCENE_JOBS" in error["next"] and runs["names"] == [] and not Path("out").exists()


def test_a_run_that_is_stopped_leaves_whole_bundles_and_goes_on_from_there(props, monkeypatch):
    from greenware.ops import build as module

    real = module.measure_drawn

    def stop(record, *args, **kw):
        if record.asset == "barrel":
            raise KeyboardInterrupt
        return real(record, *args, **kw)

    monkeypatch.setattr(module, "measure_drawn", stop)
    with pytest.raises(KeyboardInterrupt):
        many(programs=props)
    assert sorted(p.name for p in Path("out").iterdir() if not p.name.startswith(".")) == ["anvil"]
    assert sdk("check", bundle="out/anvil")["ok"] is True
    monkeypatch.setattr(module, "measure_drawn", real)
    assert statuses(many(programs=props)) == ["unchanged", "built", "built"]


# --- what it is asked for -----------------------------------------------------------------------------------------


def asked_for(answer: dict) -> list[str]:
    assert "error" not in answer, answer
    return [Path(row["program"]).name.removesuffix(".gw.py") for row in answer["programs"]]


def test_folders_patterns_and_files_go_in_the_order_given(props):
    write("programs/props/deep/drum.gw.py")
    Path("programs/props/notes.py").write_text("raise SystemExit('a helper is not a program')\n", encoding="utf-8")
    assert asked_for(many(programs=["programs/props"])) == ["anvil", "barrel", "cask"]  # only what is directly in it
    assert asked_for(many(programs=["programs/props/*.gw.py"])) == ["anvil", "barrel", "cask"]
    assert asked_for(many(programs=["programs/props/*"])) == ["anvil", "barrel", "cask"]
    assert asked_for(many(programs=["programs/props/c*.gw.py", "programs/props/deep", "programs/props/anvil.gw.py"])) \
        == ["cask", "drum", "anvil"]


def test_left_out_it_builds_every_program_in_programs(workspace):
    shutil.rmtree("programs")
    asked = [write("programs/beam.gw.py"), write("programs/arch.gw.py")]
    write("programs/props/anvil.gw.py")
    answer = many()
    assert asked_for(answer) == ["arch", "beam"] and answer["ok"] is True
    assert [row["program"] for row in answer["programs"]] == sorted(asked)


@pytest.mark.parametrize("programs, code, message, step", [
    (["programs/empty"], "NO_PROGRAM", "directly in programs/empty", "programs/*/*.gw.py"),
    (["programs/z*.gw.py"], "NO_PROGRAM", "'programs/z*.gw.py'", "programs/*.gw.py"),
    (["programs/props/anvil.gw.py"] * 2, "BAD_ARGUMENT", "anvil.gw.py is asked for twice", "once"),
    (["programs/props", "programs/props/../props/cask.gw.py"], "BAD_ARGUMENT", "cask.gw.py is asked for twice",
     "folder"),
    (["programs/props", "programs/Anvil.gw.py"], "BAD_ARGUMENT", "both write out/Anvil", "out folder"),
    (["programs/props", "programs/anvil.scene.gw.py"], "BAD_ARGUMENT", "both write out/anvil", "out folder"),
    ([], "BAD_ARGUMENT", "empty list", "leave --programs out"),
], ids=["empty folder", "no match", "twice", "twice by folder", "one folder", "scene and asset", "empty list"])
def test_a_list_that_cannot_be_meant_is_refused_before_anything_runs(props, runs, programs, code, message, step):
    Path("programs/empty").mkdir()
    error = many(programs=programs)["error"]
    assert error["code"] == code and message in error["message"] and step in error["next"], error
    assert runs["names"] == [] and not Path("out").exists()


def test_no_programs_folder_says_what_to_give(workspace):
    shutil.rmtree("programs")
    error = many()["error"]
    assert error["code"] == "NO_PROGRAM" and "programs=[" in error["next"], error


def test_text_given_for_the_list_is_refused_with_the_list_to_pass(workspace):
    error = many(programs="programs/box.gw.py")["error"]
    assert error["code"] == "BAD_ARGUMENT" and error["next"] == "pass a list: programs=['programs/box.gw.py']", error


# --- the report ---------------------------------------------------------------------------------------------------


def report(rows):
    from greenware.ops.build_many import BuildManyResult, ProgramRow

    rows = [ProgramRow(program=f"programs/world/props/{name}.gw.py", status=status,
                       bundle=None if status == "refused" else f"out/{name}",
                       error={"code": "BAD_GEOMETRY", "message": "m" * 300, "next": "n" * 200}
                       if status == "refused" else None) for name, status in rows]
    count = {s: sum(r.status == s for r in rows) for s in ("built", "unchanged", "refused")}
    return BuildManyResult(ok=not count["refused"], programs=rows, **count).within()


def test_a_few_hundred_programs_stay_inside_the_report_limit_and_name_what_is_left_out():
    from greenware.measure.report import REPORT_CHARS

    names = [(f"market_stall_with_an_awning_{i:03}", ("unchanged", "refused", "built", "built")[i % 4] if i < 80 else
              ("unchanged", "built")[i % 2]) for i in range(400)]
    found = report(names)
    assert len(found.model_dump_json()) <= REPORT_CHARS
    assert (found.built, found.unchanged, found.refused) == (200, 180, 20)
    shown = [Path(row.program).name.removesuffix(".gw.py") for row in found.programs]
    assert shown == sorted(shown)  # the order asked
    assert sum(row.status == "refused" for row in found.programs) == 20  # the rows that say most are kept
    assert not any(row.status == "unchanged" for row in found.programs)
    left = [name for rows in found.not_shown.values() for name in rows]
    for status in ("unchanged", "built"):
        *first, last = found.not_shown[status]
        more = int(last.split()[1]) if last.startswith("and ") else 0
        rows = sum(row.status == status for row in found.programs)
        assert rows + len(first) + (more or 1) == getattr(found, status)
    assert not set(left) & set(shown) and "not shown" in found.text()


def test_a_report_that_fits_leaves_nothing_out():
    found = report([(f"prop_{i:03}", "unchanged") for i in range(200)])
    assert len(found.programs) == 200 and found.not_shown == {} and "not_shown" not in found.model_dump()


def test_refusals_that_do_not_fit_are_named_too():
    from greenware.measure.report import REPORT_CHARS

    found = report([(f"prop_{i:03}", "refused") for i in range(300)])
    assert len(found.model_dump_json()) <= REPORT_CHARS
    assert 0 < len(found.programs) < 300 and len(found.programs) + len(found.not_shown["refused"]) == 300
