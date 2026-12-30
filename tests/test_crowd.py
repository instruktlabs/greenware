import numpy as np
import pytest
from greenware.crowd import assign, portrait_uv


def test_queue_and_lecture():
    for anchors in ([[i, 0, 0] for i in range(24)], [[i%6, 0, i//6] for i in range(24)]):
        params = dict(faces=range(8), outfits=range(3), repeat_m=1.1, seed=9)
        result = assign(anchors, **params)
        assert result == assign(anchors, **params)
        assert result["closest_repeat_m"] >= 1.1
        assert result["combinations"] == 24
    with pytest.raises(ValueError, match="anchor 1"):
        assign(anchors, faces=[0], outfits=[0], repeat_m=2)


def test_atlas():
    settings = dict(tile=1, grid=(2, 2), gutter=2, landmarks=(50, 30, 32, 50, 63, 80, 100, 100))
    np.testing.assert_allclose(portrait_uv([[-.5, 0], [.5, 0], [0, 2], [8, 10]], **settings),
                               [[.67, .15], [.83, .15], [.75, .315], [.9875, .4875]])
    with pytest.raises(ValueError):
        portrait_uv([[0, 0]], **{**settings, "tile": 4})


def test_level_transitions():
    from greenware.crowd import select_lods
    levels = select_lods([120, 90, 40, 15], [100, 40])
    np.testing.assert_equal(levels, [0, 1, 1, 2])
    np.testing.assert_equal(select_lods([94, 106, 37, 43], [100, 40], previous=levels), levels)
    np.testing.assert_equal(select_lods([0, 111, 35, 120], [100, 40], previous=levels), [2, 0, 2, 0])
    for args in [dict(thresholds=[40, 100]), dict(thresholds=[0]), dict(previous=[3]*4), dict(hysteresis=1)]:
        with pytest.raises(ValueError):
            select_lods([0, 10, 100, 200], **{"thresholds": [100, 40], **args})


def test_optional_vat_adapter(tmp_path):
    import os
    from pathlib import Path
    import runpy
    from greenware import build

    cli = os.environ.get("GREENWARE_THREE_VAT_CLI")
    if not cli:
        pytest.skip("Set GREENWARE_THREE_VAT_CLI to three-vat/dist/bin.js")
    tools = Path(__file__).resolve().parents[1]/"tools"
    bake = runpy.run_path(str(tools/"bake_instances.py"))["bake"]
    build(program=str(tools/"wind_vane.gw.py"), out=str(tmp_path/"bundle"), pictures=False)
    source = tmp_path/"bundle/wind_vane/wind_vane.glb"
    from greenware import readback
    from greenware.motion import deform
    import numpy as np
    model = readback.read(str(source.parent))
    for part in model.parts:
        joint = 0 if part.group == "base" else 1
        assert np.all(np.sum(part.weights*(part.joints == joint), axis=1) > .99999)
    blade = model.group("blades")[0]
    turned = deform(blade.positions, blade.joints, blade.weights, model.pose("turn", .25))
    np.testing.assert_allclose(turned[:, 1], blade.positions[:, 1], atol=1.e-6)
    assert np.abs(turned[:, 0]-blade.positions[:, 0]).max() > .2
    original = source.read_bytes()
    results = [bake(source, tmp_path/f"{mode}.glb", cli=cli, encoding=mode, clips=["turn"])
               for mode in ("auto", "delta")]
    assert [r["encoding"] for r in results] == ["rig", "delta"]
    assert results[0]["texture_bytes"] < results[1]["texture_bytes"]
    assert all(r["frames"] == 30 and r["clips"][0]["maxDelta"] > 0 for r in results)
    with pytest.raises(ValueError):
        bake(source, tmp_path/"auto.glb", cli=cli, clips=["turn"])
    assert source.read_bytes() == original
