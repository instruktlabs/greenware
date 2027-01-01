"""The agent can find the specialisms without changing the short starter overview."""
import asyncio
import re
from pathlib import Path

import numpy as np
from greenware import read
from greenware.guide import list_skills, read_skill, skill_files, skill_names
from greenware.guide.catalog import entries_by_id
from greenware.motion import Skeleton, deform, rotate
from greenware.ops.mcp import server
from helpers.three_ways import sdk

WORKED = {"greenware-rig-animate", "greenware-retopologize"}
NAMES = WORKED | {"greenware-humanoid"}


def test_workflows_install_beside_the_starter_skills_and_read_over_mcp(workspace):
    from fastmcp import Client

    result = sdk("init", path="new", skills=True)
    assert "error" not in result
    folder = workspace / "new"
    assert {s.name for s in list_skills(specialists=True)} - {s.name for s in list_skills()} == NAMES
    assert {s["name"] for s in sdk("discover", capabilities=True)["capabilities"]["skills"]} >= NAMES

    async def read_all():
        async with Client(server()) as client:
            for name in NAMES:
                uri = f"greenware://skills/{name}"
                body = (await client.read_resource(uri))[0].text
                assert body == read_skill(name)
                assert name in (folder / "AGENTS.md").read_text(encoding="utf-8")
                assert body.encode("utf-8") == (folder / ".agents/skills" / name / "SKILL.md").read_bytes()

    asyncio.run(read_all())


def test_every_guide_entry_a_skill_names_is_there_and_the_newer_tools_are_named():
    named = {entry: name for name in skill_names() for text in skill_files(name).values()
             for entry in re.findall(r"\b(?:api|geom|guide|kind|technique):[a-z0-9][a-z0-9_-]*", text)}
    assert not set(named) - set(entries_by_id())
    assert {"technique:studio", "technique:camera-match", "technique:crowds", "technique:portable-motion"} <= set(named)


def test_importing_motion_is_taught_in_one_skill():
    """The character skill sends the reader to the rigging skill, and keeps what clothes and hands add."""
    rigging, character = skill_files("greenware-rig-animate"), skill_files("greenware-humanoid")
    assert "retarget" in rigging["references/imported-motion.md"].lower()
    assert "greenware-rig-animate" in character["references/motion.md"]
    lines = {line for line in rigging["references/imported-motion.md"].splitlines() if len(line) > 40}
    assert not lines & set(character["references/motion.md"].splitlines())


def test_the_figure_family_example_warns_outside_its_suggestion_and_its_measure_finds_the_fold(workspace):
    from greenware.measure.patch import region_bends

    text = skill_files("greenware-humanoid")["references/figure-families.md"]
    assert "references/figure-families.md" in read_skill("greenware-humanoid")
    program = text.split("```python\n")[1].split("```")[0]

    def bend(**params):
        result = sdk("build", program="programs/mask.gw.py", text=program, params=params)
        assert not result.get("error"), result
        part, = read(Path(result["bundle"])).parts
        x, _, z = part.positions.T
        cheek = (abs(abs(x) - .036) < .015) & (abs(z + .02) < .02)
        found = region_bends(part.positions, part.indices, {"cheek": cheek}, height=.0002)["cheek"].bend_deg
        return found, [w for w in result["warnings"] if "suggested" in w]

    good, quiet = bend()
    inside, still_quiet = bend(cheek=.004)
    outside, warned = bend(cheek=.012)
    assert quiet == still_quiet == [] and len(warned) == 1 and "cheek is 0.012" in warned[0]
    assert inside < good + 2 and outside > good + 4, (good, inside, outside)


def test_the_cast_example_shows_everyone_at_one_scale(workspace):
    """Each face fills as much of its cell as it does on its own: the same camera and size for everyone."""
    import numpy as np
    from PIL import Image

    mask, cast = (block.split("```")[0] for block in
                  skill_files("greenware-humanoid")["references/figure-families.md"].split("```python\n")[1:3])
    Path("programs/mask.gw.py").write_text(mask, encoding="utf-8")
    result = sdk("build", program="programs/cast.scene.gw.py", text=cast)
    assert not result.get("error"), result
    people = ("first", "long_nose", "full_cheeks")
    drawn = sdk("picture", bundle=result["bundle"], name="faces", each=True, views=[
        {"at": who, "from": "front", "distance": 1, "ortho_height": .26, "size": 256} for who in people])
    assert not drawn.get("error"), drawn
    sheet = Path(drawn["pictures"][0])
    cells = [np.asarray(Image.open(sheet.with_name(f"faces.{n}.png")).convert("RGB")).astype(int) for n in (1, 2, 3)]
    wide = [int((abs(c[20:200] - c[2, 2]).sum(axis=2) > 24).any(axis=0).sum()) for c in cells]
    assert max(wide) - min(wide) <= 1 and abs(wide[0] / 256 - .14 / .26) < .02, wide
    assert abs(cells[0] - cells[1]).max() > 24, "the nose is longer"


def test_worked_rig_and_reflow_examples_can_be_inspected_after_build(workspace):
    for name in sorted(WORKED):
        program = read_skill(name).split("```python\n")[1].split("```")[0]
        key = "ribbon" if name.endswith("animate") else "cuff"
        result = sdk("build", program=f"programs/{key}.gw.py", text=program)
        assert not result.get("error") and not result["warnings"], result
        assert sdk("check", bundle=result["bundle"])["ok"]
        asset = read(Path(result["bundle"]))
        part, = asset.parts
        if key == "cuff":
            assert len(part.indices) == 32
        else:
            rig = Skeleton.from_built(asset)
            assert set(rig.names) == {"stem", "tip"}
            m = rig.pose({"tip": rotate((1, 0, 0), 90)})
            v = deform(part.positions, part.joints, part.weights, m)
            np.testing.assert_allclose(v[part.positions[:, 2] > .59, 1:], [[-.3, .3]] * 2, atol=1.e-6)
