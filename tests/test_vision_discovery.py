"""Visual QA must be discoverable without installing OpenCV or opening a human workflow."""
from importlib.resources import files

import pytest

from greenware.ops.discover import discover


def test_display_rgb_flattens_partial_coverage_without_changing_source():
    from PIL import Image
    from greenware.measure.vision import display_rgb

    image = Image.new("RGBA", (3, 1))
    image.putdata([(255, 20, 0, 0), (255, 20, 0, 128), (255, 20, 0, 255)])
    assert display_rgb(image, [15, 0, 60]).tolist() == [[[15, 0, 60], [135, 10, 30], [255, 20, 0]]]
    assert image.getpixel((1, 0)) == (255, 20, 0, 128)
    for bad in ([-1, 0, 0], [0, 256, 0], [1.5, 0, 0], [1, 2]):
        with pytest.raises(ValueError, match="backdrop"):
            display_rgb(image, bad)


@pytest.mark.parametrize(("query", "tool"), [
    ("black-and-white silhouette detection", "compare_views"),
    ("difference heatmaps", "compare_views"),
    ("local defect", "compare_views"),
    ("close-ups of localized defects", "compare_views"),
    ("region of interest", "compare_views"),
    ("sensor shift", "compare_views"),
    ("screen space noise", "compare_views"),
    ("reprojection residual", "compare_views"),
    ("cross-checking multiple angles", "qa_run"),
    ("compare angles", "compare_views"),
    ("animation flicker", "qa_run"),
    ("temporal quality", "qa_run"),
    ("compare engines", "compare_views"),
    ("independent views", "qa_run"),
    ("motion jitter", "qa_run"),
    ("optical flow", "qa_run"),
    ("visual regression", "qa_run"),
    ("object id map", "qa_run"),
    ("capture manifest", "qa_run"),
    ("standalone GLB", "qa_run"),
    ("inspect GLB", "qa_run"),
    ("studio capture", "qa_run"),
    ("surface pick", "qa_run"),
    ("pixel to uv", "qa_run"),
    ("residual peaks", "qa_run"),
    ("pinprick", "qa_run"),
    ("sparkles", "qa_run"),
    ("single frame streak", "qa_run"),
    ("hot pixel", "qa_run"),
    ("neutral bind", "qa_run"),
])
def test_visual_search(query, tool):
    hits = discover(query=query).model_dump()["matches"]
    assert hits[0]["id"] == "api:" + tool


def test_visual_discovery_links_generic_workflows():
    hits = discover(query="OpenCV").model_dump()["matches"]
    assert {h["id"] for h in hits[:2]} == {"api:compare_views", "api:qa_run"}
    for name in ("author-asset", "check-asset", "remix-asset", "humanoid"):
        skill = files("greenware.guide").joinpath("skills", f"greenware-{name}", "SKILL.md")
        text = skill.read_text(encoding="utf8")
        assert "compare_views" in text and "qa_run" in text, name
