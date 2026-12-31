"""Bake named clips of a Greenware GLB into textures, with a three-vat you installed yourself.

    python tools/bake_instances.py out/wind_vane/wind_vane.glb out/vane.glb --clip turn --cli PATH/three-vat/dist/bin.js
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from greenware.bundle.read import parse_glb


def bake(source, dest, *, cli, clips, fps=30, encoding="auto", max_side=4096, max_bytes=64 * 1024**2):
    """Write a new GLB with the clips baked in, and return its sizes. The source is only read."""
    source, dest, cli = Path(source), Path(dest), Path(cli).resolve()
    if dest.suffix.lower() != ".glb" or dest.exists():
        raise ValueError(f"{dest} must be a new .glb file")
    if not cli.is_file():
        raise ValueError(f"{cli} is not a file: give the installed three-vat/dist/bin.js")
    held = [clip.get("name") for clip in parse_glb(source.read_bytes())[0].get("animations", [])]
    if not clips or len(set(clips)) != len(clips) or not set(clips) <= set(held):
        raise ValueError(f"name each clip once, from those the GLB holds: {', '.join(map(str, held)) or 'none'}")
    with tempfile.TemporaryDirectory() as folder:
        # three-vat also reads a vat.config.json beside its input. A copy on its own keeps to these arguments.
        copy, baked = Path(folder, "input.glb"), Path(folder, "baked.glb")
        shutil.copyfile(source, copy)
        subprocess.run(["node", str(cli), "bake", str(copy), "--clips", ",".join(clips), "--fps", str(fps),
                        "--encoding", encoding, "--max-texture-size", str(max_side), "--max-bytes", str(max_bytes),
                        "--out", str(baked)], cwd=folder, check=True)
        doc, _ = parse_glb(baked.read_bytes())
        made = doc["extensions"]["THREEVAT_vat"]
        layers = made["layers"].values()
        size = sum(doc["bufferViews"][layer["bufferView"]]["byteLength"] for layer in layers)
        if size > max_bytes or any(max(layer["width"], layer["height"]) > max_side for layer in layers):
            raise ValueError("the baked textures are over the limits: bake fewer clips or a lower --fps")
        if {clip["name"] for clip in made["clips"]} != set(clips):
            raise ValueError("three-vat left out a clip")
        with dest.open("xb") as file:
            file.write(baked.read_bytes())
    return {"file": str(dest), "encoding": made["encoding"], "texture_bytes": size, "frames": made["totalFrames"],
            "clips": sorted(clips)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path, help="a new .glb")
    parser.add_argument("--cli", type=Path, required=True, help="the installed three-vat/dist/bin.js")
    parser.add_argument("--clip", action="append", required=True, dest="clips", help="repeat for more clips")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--encoding", choices=("auto", "rig", "delta"), default="auto")
    parser.add_argument("--max-side", type=int, default=4096, help="longest texture side in pixels")
    parser.add_argument("--max-bytes", type=int, default=64 * 1024**2, help="all baked textures together")
    print(json.dumps(bake(**vars(parser.parse_args())), indent=2))
