"""Build revisable 3D game assets and scenes from Python, inspect them and export glTF bundles.

Greenware is open source. See https://github.com/instruktlabs/greenware for
the source and CONTRIBUTING.md or https://github.com/instruktlabs/greenware/issues for bugs.
"""

__version__ = "0.1.6"

# Cache the empty implementation package before exposing the identically named SDK
# operation. Later imports of its children then leave the lazy public binding alone.
# `draw` is the same: the drawing code's package, and the function that gives what a shape draws (MS-13).
# So `from greenware.draw import kinds`, `from greenware.draw.kinds import draw_shape` and
# `import greenware.draw.kinds` work, and `import greenware.draw.kinds as kinds` does not (it reads the
# attribute, the function), as for `measure` and `matrix`.
from . import draw, matrix, measure
del draw, matrix, measure

_READBACK = frozenset({"draw", "read"})

# The calls that declare a parameter in PARAMS, and a family's shared values (MS-16), written `declare.number(...)`
#. Only the namespace is exported: its calls stay out of `import *`.
from . import declare

_AUTHOR_EXPORTS = frozenset({
    "Asset", "AssetRef", "BoneRef", "Drop", "Moves", "PartRef", "Scene", "Shape", "Streams",
    "bevel", "block", "box", "capsule", "card", "cut", "cylinder", "drop", "ellipsoid", "fold", "hinge",
    "intersect", "join", "loft", "mesh", "panel", "replaces", "revolve", "ribbon", "show_from", "slide",
    "simplify", "sphere", "stem", "streams", "sweep", "tube", "chamfer", "fillet",
})


def __getattr__(name: str):
    """Load author symbols, geom, errors, and operations on first use, so `import greenware` stays light."""
    if name == "GreenwareError":
        from greenware.errors import GreenwareError

        globals()["GreenwareError"] = GreenwareError
        return GreenwareError
    if name in ("geom", "terrain"):
        import importlib

        mod = (importlib.import_module("greenware.geom") if name == "geom"
               else importlib.import_module("greenware.terrain"))
        globals()[name] = mod
        return mod
    if name in _READBACK:
        import greenware.readback as readback

        val = getattr(readback, name)
        globals()[name] = val
        return val
    if name in _AUTHOR_EXPORTS:
        import greenware.author as author

        val = getattr(author, name)
        globals()[name] = val
        return val
    from greenware.ops.table import load_all

    ops = load_all(collection=True)
    if name in ops:
        return ops[name].fn
    raise AttributeError(f"module 'greenware' has no attribute {name!r}")


def __dir__() -> list[str]:
    from greenware.ops.table import load_all

    return sorted(set(globals()) | set(__all__) | set(load_all(collection=True)))


__all__ = ["Asset", "AssetRef", "BoneRef", "Drop", "GreenwareError", "Moves", "PartRef", "Scene", "Shape", "Streams", "bevel", "block", "box", "capsule",
           "card", "cut", "cylinder", "draw", "drop", "ellipsoid", "fold", "geom", "hinge", "intersect", "join", "loft", "mesh", "panel", "read",
           "replaces", "revolve", "ribbon", "show_from", "simplify", "slide", "sphere", "stem", "streams", "sweep", "tube", "declare",
           "chamfer", "fillet"]
