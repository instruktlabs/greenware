"""Turn a verified build into one standalone GLB for a browser viewer."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from greenware.bundle.scene import glb_name
from greenware.bundle.storage import bad_bundle, file_inventory, relative_file
from greenware.errors import GreenwareError
from greenware.ops.export import _credit
from greenware.ops.library import _apart, _new, _path, _publication, _writing

from .glb import encode

__all__ = ["optimize"]


def _source(found, level):
    if hasattr(found, "opened"):
        if level != 0:
            raise GreenwareError("BAD_ARGUMENT", "A scene has no numbered web levels.",
                                 "Choose level 0 for the assembled scene.")
        return found.opened.found.held[glb_name(found.asset)]
    levels = found.sidecar["levels"]
    if level >= len(levels):
        raise GreenwareError("BAD_ARGUMENT", f"This asset has {len(levels)} levels.",
                             f"Choose an integer from 0 to {len(levels)-1}.")
    name = levels[level]["file"]
    listed, generation = file_inventory(found.path, found.sidecar["files"], found.asset)
    raw = relative_file(found.path, name).read_bytes()
    if generation != found.generation or sha256(raw).hexdigest() != listed.get(name):
        raise bad_bundle("the asset changed during the copy")
    return raw


def _identification(found):
    latest = _credit(found, None)[-1]
    return dict(asset=found.asset, source=found.sidecar["source"], generation=found.generation,
                licence=latest["licence"], authors=latest["authors"])


def optimize(bundle: str | Path, out: str | Path, *, level: int = 0, profile: str = "balanced",
             meshopt: bool = True, omit_test: bool = False, omit_unused_uvs: bool = False,
             max_bytes: int | None = None) -> dict:
    """Write a single web GLB plus a local report to a new directory.

    Use a full Greenware asset or scene. Exact keeps each decoded pixel.
    Balanced tests bounded reductions per map. Compact also rounds shading.
    All three preserve positions, UVs, animations and skin weights. The result is a viewer derivative. Use export()
    to supply the original engine helpers, editing history or far levels.
    omit_unused_uvs leaves out each texture coordinate set that no map of its
    material uses, named values among them. Keep them if your own shader reads one
    or you will add a texture later.
    """
    if (not isinstance(bundle, (str, Path)) or not isinstance(out, (str, Path)) or
            type(level) is not int or level < 0 or type(meshopt) is not bool or type(omit_test) is not bool
            or type(omit_unused_uvs) is not bool
            or not isinstance(profile, str) or profile not in ("exact", "balanced", "compact") or
            max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1)):
        raise GreenwareError("BAD_ARGUMENT", "The web copy options are invalid.",
                             "Give two paths, a nonnegative integer level, exact, balanced or compact, boolean switches "
                             "and optionally a positive integer max_bytes.")
    with _writing():
        origin, dest = _path(bundle), _path(out)
        _apart(dest, origin)
        with _new(dest) as stage:
            # Hold the read lock only while verifying and capturing the full generation.
            with _publication(origin, recover=False) as found:
                raw = _source(found, level)
                report = _identification(found)
                if hasattr(found, "opened"):
                    report["children"] = [_identification(c) for c in found.opened.assets]
            try:
                result, audit = encode(raw, profile=profile, compress=meshopt, omit_test=omit_test,
                                       omit_unused_uvs=omit_unused_uvs)
            except (KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError):
                raise bad_bundle("invalid layout in the GLB for the web copy") from None
            if max_bytes is not None and len(result) > max_bytes:
                raise GreenwareError("BAD_ARGUMENT", f"The web copy needs {len(result)} bytes, over {max_bytes}.",
                                     f"Retry with max_bytes={len(result)} or reduce your largest maps.")
            filename = report["asset"] + ".glb"
            report.update(audit, profile=profile, level=level, file=filename, format="greenware-web-1")
            relative_file(stage, filename).write_bytes(result)
            (stage/"report.json").write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n",
                                             encoding="utf-8", newline="\n")
    return report
