"""Geometry, curve, profile, frame, mesh, and color helpers for Greenware programs.

These helpers operate strictly on NumPy arrays and plain numbers; they never mutate an Asset.
"""
from __future__ import annotations

from greenware.geom.curves import (
    arc,
    bezier,
    bone_toward,
    bone_world_frame,
    catmull_rom,
    circle_frames,
    parallel_frames,
    rounded_path,
)
from greenware.geom.fairing import remesh, smooth_mesh
from greenware.geom.guides import resample_guide, ribbon_guide
from greenware.geom.mirror import mirror_bones
from greenware.geom.ops import (
    box_project_uv,
    compute_normals,
    fill,
    merge_meshes,
    mirror_mesh,
    place_copies,
    srgb_hex,
    surface,
    transform_mesh,
)
from greenware.geom.profiles import profile_circle, profile_rect, profile_rounded_rect
from greenware.geom.strips import StripLayout, StripMesh, StripPatch, StripRegion, pack_strips

__all__ = [
    "StripLayout",
    "StripMesh",
    "StripPatch",
    "StripRegion",
    "arc",
    "bezier",
    "bone_toward",
    "bone_world_frame",
    "box_project_uv",
    "catmull_rom",
    "circle_frames",
    "compute_normals",
    "fill",
    "merge_meshes",
    "mirror_bones",
    "mirror_mesh",
    "pack_strips",
    "parallel_frames",
    "place_copies",
    "profile_circle",
    "profile_rect",
    "profile_rounded_rect",
    "remesh",
    "resample_guide",
    "ribbon_guide",
    "rounded_path",
    "smooth_mesh",
    "srgb_hex",
    "surface",
    "transform_mesh",
]
