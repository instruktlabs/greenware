"""Review a set of matched pictures that an engine or another program saved."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from greenware.errors import Fault, GreenwareError
from greenware.ops.paths import shown
from greenware.ops.table import operation

_LISTED = 8


class CaptureReview(BaseModel):
    pictures: list[str]
    report: str = Field(description="qa.json: every view, sequence and measure")
    page: str = Field(description="index.html: every pair to look through in a browser")
    views: int
    splits: dict[str, dict[str, Any]]
    warnings: list[str] = Field(description="what to look at first")
    most_changed: list[dict[str, Any]] = Field(description=f"up to {_LISTED} views")
    sequences: list[dict[str, Any]] = Field(description=f"up to {_LISTED} sequences. report has the rest")
    _image_bytes: tuple[bytes, ...] = PrivateAttr(default=())

    def text(self) -> str:
        lines = [f"{name}   {split['views']} views   {split['changed_px']:,} of {split['px']:,} pixels changed"
                 for name, split in self.splits.items()]
        lines += [f"  {row['view']}   {row['changed_fraction'] or 0:.2%}   largest at {row['at']}" for row in self.most_changed]
        lines += [f"sequence {row['sequence']} {row['camera']}   {row['frames']} frames   {row['new_repeats']} new repeats"
                  for row in self.sequences]
        return "\n".join([*lines, *(f"look: {line}" for line in self.warnings), *self.pictures, self.page, self.report])


@operation("qa_run", pictures=True)
def qa_run(manifest: str, out: str, sparkles: int | None = None, flow: bool = False) -> CaptureReview:
    """Compare many views an engine saved before and after a change, still or in motion.

    A JSON manifest beside the pictures names each view's two pictures. Every pair is compared as compare_views does.
    It draws nothing and reads no bundle. discover(ids=['api:qa_run']) has the manifest's fields.

    Args:
        manifest: the greenware.capture/1 JSON file. The pictures it names are in its folder or below.
        out: a new folder for overview.png, index.html, qa.json and the pictures of each view and sequence.
        sparkles: also look for bright specks and thin streaks at least this much brighter than what is around them, 1 to
            255. Start at 40.
        flow: also measure the change left in each sequence once movement is taken out. Slower.
    """
    from greenware.measure.capture import inspect, read_manifest
    from greenware.ops.library import _new, _path, _writing

    try:
        if sparkles is not None and not 1 <= sparkles <= 255:
            raise Fault(f"sparkles is {sparkles}, not a brightness from 1 to 255", "start at 40, or leave it out")
        capture, shots = read_manifest(manifest)
        dest = _path(out)
        with _writing(), _new(dest) as stage:
            report = inspect(capture, shots, stage, find_sparkles=sparkles, follow_motion=flow)
            overview = (stage / "overview.png").read_bytes()
    except Fault as fault:
        raise GreenwareError("BAD_ARGUMENT", str(fault), fault.next or "correct the manifest") from None

    rows = sorted(report["views"].items(), key=lambda item: -(item[1]["changed_fraction"] or 0))
    result = CaptureReview(
        pictures=[shown(dest / "overview.png")], report=shown(dest / "qa.json"), page=shown(dest / "index.html"),
        views=len(rows), splits=report["splits"], warnings=report["warnings"],
        most_changed=[{"view": name, "changed_fraction": row["changed_fraction"], "max_delta": row["max_delta"],
                       "at": row["largest_changes"][0]["box"]} for name, row in rows[:_LISTED] if row["largest_changes"]],
        sequences=[{"sequence": row["sequence"], "camera": row["camera"], "split": row["split"],
                    "frames": len(row["frames"]), "new_repeats": len(row["new_repeats"]),
                    "largest_change": row["after"]["regions"]["frame"]["largest_change"]}
                   for row in report["sequences"][:_LISTED]])
    result._image_bytes = (overview,)
    return result
