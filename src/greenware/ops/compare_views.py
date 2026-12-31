"""Compare saved pictures of one view, whatever drew them: Greenware, a game engine or another program."""
from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from greenware.errors import Fault, GreenwareError
from greenware.ops.paths import resolve, shown
from greenware.ops.table import operation

MOST_VIEWS = 16
_ANSWERED = ("box", "changed_px", "rms", "max_delta")  # of a region or an area of change. views.json has the rest


class ViewComparison(BaseModel):
    pictures: list[str]
    report: str = Field(description="views.json: every measure, setting and crop")
    folder: str = Field(description="holds overview.png, and for each view its change picture, outlines and crops")
    views: dict[str, dict[str, Any]]
    _image_bytes: tuple[bytes, ...] = PrivateAttr(default=())

    def text(self) -> str:
        from greenware.measure.vision import caption

        lines = []
        for name, view in self.views.items():
            lines.append(caption(name, view))
            lines += [f"  region {region}   {row['changed_px']:,} changed   largest difference {row['max_delta']}"
                      for region, row in view["regions"].items()]
            lines += [f"  changed at {row['box']}   {row['changed_px']:,} pixels" for row in view["largest_changes"][:3]]
        return "\n".join([*lines, *self.pictures, self.report])


def _views(before, after, pairs, options) -> dict[str, tuple]:
    """Each view's two pictures and settings, checked as far as they can be without comparing anything."""
    from greenware.measure.vision import check_settings, check_sizes, joined, short_name

    if pairs is None:
        if before is None or after is None:
            raise Fault("compare_views needs two pictures", "give before and after, or several views in pairs")
        pairs = {"view": {"before": before, "after": after}}
    elif before is not None or after is not None:
        raise Fault("compare_views was given pairs together with before or after", "give one or the other")
    if not 1 <= len(pairs) <= MOST_VIEWS:
        raise Fault(f"pairs has {len(pairs)} views, and one comparison takes 1 to {MOST_VIEWS}",
                    "compare the rest in another call, with another out folder")
    shared = check_settings(options or {}, "options")
    views = {}
    for name, pair in pairs.items():
        if not short_name(name):
            raise Fault(f"{str(name)[:70]!r} cannot name a view", "use 1 to 64 printable characters")
        where = f"view {name}"
        if not isinstance(pair, dict) or not all(isinstance(pair.get(k), (str, os.PathLike)) for k in ("before", "after")):
            raise Fault(f"{where} does not name two pictures",
                        "write it as {'before': 'a.png', 'after': 'b.png'}, with any settings of its own beside them")
        own = check_settings({k: v for k, v in pair.items() if k not in ("before", "after")}, where)
        settings = joined(shared, own, where)
        check_sizes(pair["before"], pair["after"], settings, where)
        views[name] = pair["before"], pair["after"], settings
    return views


@operation("compare_views", pictures=True)
def compare_views(out: str, before: str | None = None, after: str | None = None, pairs: dict | None = None,
                  options: dict | None = None) -> ViewComparison:
    """Compare two saved pictures of the same view, or up to 16 pairs: which pixels changed, by how much and where.

    Both pictures of a pair must be drawn with the same camera at the same size. They can come from Greenware, a
    game engine or any other program. Nothing is redrawn, resized or aligned, and no bundle is read.

    Args:
        out: a new folder for the overview, the change pictures, the crops and views.json.
        before: the picture to compare with.
        after: the picture that may have changed.
        pairs: several views in place of before and after, by name: {"front": {"before": "a.png", "after": "b.png"}}.
            A view can carry its own settings beside its two pictures.
        options: settings for every view. regions names boxes to measure, as [x, y, width, height]. alpha=True,
            background=[r, g, b] or masks=[file, file] says what is foreground, and then the outlines are compared
            too. matte is the colour a transparent picture is shown over. threshold is the change in a channel that
            counts, 18 of 255 when not given. discover(ids=['api:compare_views']) explains them all.
    """
    from greenware.measure.vision import review
    from greenware.ops.library import _new, _path, _writing

    try:
        views = _views(before, after, pairs, options)
        dest = _path(out)
        with _writing(), _new(dest) as stage:
            reports = review(views, stage, lambda path: shown(resolve(path)))
            overview = (stage / "overview.png").read_bytes()
    except Fault as fault:
        raise GreenwareError("BAD_ARGUMENT", str(fault), fault.next or "correct the pictures or options") from None

    def brief(row: dict) -> dict:
        return {key: row[key] for key in _ANSWERED}

    answer = ViewComparison(
        pictures=[shown(dest / "overview.png")], report=shown(dest / "views.json"), folder=shown(dest),
        views={name: {**{k: v for k, v in report.items() if k not in ("before", "after", "settings", "crop")},
                      "regions": {region: brief(row) for region, row in report["regions"].items()},
                      "largest_changes": [brief(row) for row in report["largest_changes"]]}
               for name, report in reports.items()})
    answer._image_bytes = (overview,)
    return answer
