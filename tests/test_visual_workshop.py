"""The installed workshop should work from a fresh local copy."""
import json
import runpy
from hashlib import sha256

import pytest
from PIL import Image

from greenware import examples
from greenware.ops.discover import discover


@pytest.mark.parametrize(("words", "technique"), [
    ("hill climbing", "targeted-refinement"),
    ("refine_rotor", "targeted-refinement"),
    ("irradiance", "texture-transfer"),
    ("fit_irradiance", "texture-transfer"),
    ("edit_surface", "landmark-registration"),
    ("local sculpt", "landmark-registration"),
    ("glb receipt", "external-modeling"),
    ("glb_bridge.mjs", "external-modeling"),
])
def test_routes_to_edit_tools(words, technique):
    assert discover(query=words).matches[0]["id"] == f"technique:{technique}"


def test_installed_visual_workshop(tmp_path):
    rotor = examples.search("hill climbing")[0]
    seat = examples.search("local sculpt")[0]
    assert (rotor["id"], seat["id"]) == ("example:visual_qa/rotor", "example:visual_qa/seat")
    assert rotor["sha256"] == seat["sha256"]
    assert rotor["requires"] == ["vision"]
    assert set(seat["requires"]) == {"vision", "skin", "runner"}
    folder = examples.copy(seat["id"], out=tmp_path).parent
    for name in ("fit_seat.py", "delight_tin.py", "irradiance_tin.py", "qa_capture.py", "qa_sparkles.py", "refine_rotor.py",
                 "seat.gw.py", "rotor.gw.py", "README.md"):
        assert (folder / name).is_file()
    assert "candidate.json" in (folder / "README.md").read_text(encoding="utf8")


def test_handoff_keeps_incumbent_on_veto_and_checks_rebuild(tmp_path):
    pytest.importorskip("cv2")
    entry = examples.copy("example:visual_qa/rotor", out=tmp_path)
    handoff = runpy.run_path(str(entry.with_name("refine_rotor.py")))["handoff"]
    out = tmp_path / "check"
    path = "base/export/rotor/rotor.glb"
    for split in ("train", "holdout"):
        glb = out / split / path
        glb.parent.mkdir(parents=True)
        glb.write_bytes(b"original")
    (out / "frozen.json").write_bytes(b"{}")
    (out / "train/base/params.json").write_bytes(b'{"blade": 0.18}')
    (out / "train/reference").mkdir()
    for role in ("base", "reference"):
        Image.new("L", (4, 4)).save(out / "train" / role / "1-ids.png")
    record = dict(training_choice="trial-001", decision="keep incumbent", captures={"holdout": {}},
                  incumbent={"blade": .18}, proposal={"blade": .24},
                  plan={"train": [{}, dict(camera="front", light="left", pose="rest")]})
    retained = handoff(out, record)
    assert retained == json.loads((out / "candidate.json").read_bytes())
    assert retained["selected"] == "base" and not retained["approved"]
    assert retained["glb"] == f"train/{path}"
    assert retained["sha256"] == sha256(b"original").hexdigest()
    record["incumbent"]["blade"] = .16
    with pytest.raises(ValueError, match="settings"):
        handoff(out, record)
    (out / "holdout" / path).write_bytes(b"not the same export")
    with pytest.raises(ValueError, match="GLB changed"):
        handoff(out, record)
