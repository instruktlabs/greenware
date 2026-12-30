import json

import numpy as np
import pytest

from greenware.measure.refine import Control, Frame, View, refine

cv = pytest.importorskip("cv2")


def design(view, length, *, blur=False, drift=False, leak=False, freeze=False):
    ids = np.zeros((64, 72), dtype=np.uint16)
    y = (27 if view.camera == "front" else 21)+(0 if freeze else view.frame)
    ids[5:14, 8:40] = 2
    ids[y:y+20, 8:8+int(length)] = 1
    rgb = np.full((*ids.shape, 3), 20, dtype=np.uint8)
    rgb[ids == 1] = 180 if view.light == "studio" else 160
    rgb[ids == 2] = 80 if leak else 240
    rgb[y+3:y+17:3, 9:22] = 42
    if blur:
        rgb = cv.GaussianBlur(rgb, (7, 7), 1.5)
    return Frame(rgb, ids, dict(stamp=(18 if drift else 14, 24)))


def setup(root):
    return dict(asset="gauge", out=root, labels={1: "pointer", 2: "frame"},
                controls={"width": Control(22., 18., 40., 8., (1,)),
                          "frame": Control(32., 16., 48., 4., (2,))},
                train=[View("front", "studio", "on")],
                holdout=[View("side", "sun", "open")],
                reference=lambda views, _: [design(v, 34) for v in views],
                render=lambda p, views, _: [design(v, p["width"]) for v in views])


def test_search_freezes_then_checks_one_winner(tmp_path):
    root = tmp_path/"case"
    opts = setup(root)
    seen = []
    def render(p, views, folder):
        if views[0].camera == "side":
            assert (root/"frozen.json").exists()
            seen.append(p["width"])
        return [design(v, p["width"]) for v in views]
    opts["render"] = render
    record = refine(**opts)
    assert record["decision"] == "await human review"
    assert record["localization"]["controls"] == ["width"]
    assert seen == [22, 34]
    assert record["proposal"] == {"width": 34, "frame": 32}
    assert record["trials"][0]["guards"]
    assert record["training_loss"] == record["holdout_after"]["loss"] == 0
    assert json.loads((root/"result.json").read_text())["proposal"] == record["proposal"]
    for folder in ("change", "residual"):
        assert (root/folder/"index.html").is_file()
        assert (root/folder/"qa.json").is_file()
    assert (root/"comparison.png").is_file()
    with pytest.raises(FileExistsError):
        refine(**opts)


@pytest.mark.parametrize("attack,reason", [("blur", "detail"), ("drift", "landmark"), ("leak", "outside")])
def test_similar_but_destructive_edit_rejected(tmp_path, attack, reason):
    opts = setup(tmp_path/attack)
    def render(p, views, folder):
        assert views[0].camera == "front"
        return [design(v, p["width"], **{attack: p["width"] != 22}) for v in views]
    opts.update(render=render, budget=2)
    record = refine(**opts)
    assert record["decision"] == "keep incumbent"
    assert len(record["trials"]) == 2
    assert any(reason in guard for guard in record["trials"][1]["guards"])
    assert "holdout_after" not in record


def test_unseen_motion_stalls_veto_training_winner(tmp_path):
    opts = setup(tmp_path/"motion")
    opts.update(train=[View("front", "studio", "on", "tick", i) for i in range(3)],
                holdout=[View("side", "sun", "open", "roll", i) for i in range(3)])
    opts["render"] = lambda p, views, _: [design(v, p["width"], freeze=v.camera=="side" and p["width"]==34)
                                          for v in views]
    record = refine(**opts)
    assert record["decision"] == "keep incumbent"
    assert record["proposal"]["width"] == 34
    assert any("frozen" in g for g in record["holdout_after"]["guards"])
    assert record["training_loss"] == 0.


def test_labeled_holdout_reusing_training_pixels_fails(tmp_path):
    opts = setup(tmp_path/"reuse")
    opts["reference"] = lambda views, _: [design(opts["train"][0], 34)]
    opts["render"] = lambda p, views, _: [design(opts["train"][0], p["width"])]
    record = refine(**opts)
    assert "repeated training pixels" in record["holdout_after"]["guards"]
    assert record["decision"] == "keep incumbent"


def test_invalid_bound_and_split_block_callbacks(tmp_path):
    opts = setup(tmp_path/"invalid")
    opts["reference"] = lambda views, _: pytest.fail("Should have failed before opening captures")
    with pytest.raises(ValueError, match="camera"):
        refine(**{**opts, "holdout": opts["train"]})
    with pytest.raises(ValueError, match="control"):
        refine(**{**opts, "controls": {"width": Control(25, 5, 14, 1, (1,))}})
    assert not opts["out"].exists()
