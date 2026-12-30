"""Bake clips from a local Greenware GLB with a separately installed three-vat CLI."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from subprocess import run
from tempfile import TemporaryDirectory


def _glb(path):
    with path.open("rb") as file:
        header = file.read(20)
        if (header[:8] != b"glTF\x02\x00\x00\x00" or header[16:] != b"JSON"
                or int.from_bytes(header[8:12], "little") != path.stat().st_size):
            raise ValueError("Expected a complete GLB 2.0 asset")
        data = json.loads(file.read(int.from_bytes(header[12:16], "little")))
    if any("uri" in item for key in ("buffers", "images") for item in data.get(key, [])):
        raise ValueError("Use a self-contained GLB")
    return data


def bake(source, dest, *, cli, clips, fps=30, encoding="auto", max_side=4096, max_bytes=64*1024**2):
    """Bake without changing the original or any previous destination."""
    source, dest = Path(source), Path(dest)
    if dest.suffix.lower() != ".glb" or dest.exists():
        raise ValueError("Choose a new output .glb")
    if encoding not in ("auto", "rig", "delta") or min(fps, max_side, max_bytes) < 1:
        raise ValueError("Supply a supported encoding and positive sample rate and limits")
    if not clips or len(clips) != len(set(clips)) or any(not c or "," in c or c.startswith("-") for c in clips):
        raise ValueError("Select distinct named clips")
    available = {a.get("name") for a in _glb(source).get("animations", [])}
    if set(clips)-available:
        raise ValueError("Requested clip missing from input")
    with TemporaryDirectory() as directory:
        # An adjacent vat.config.json could change sampling. Use only the explicit arguments.
        src, out = Path(directory)/"input.glb", Path(directory)/"baked.glb"
        copyfile(source, src)
        run(["node", str(Path(cli).resolve()), "bake", str(src), "--clips", ",".join(clips),
             "--fps", str(fps), "--encoding", encoding, "--max-texture-size", str(max_side),
             "--max-bytes", str(max_bytes), "--out", str(out)], cwd=directory, check=True)
        data = _glb(out)
        ext = data["extensions"]["THREEVAT_vat"]
        layers = ext["layers"].values()
        total = sum(data["bufferViews"][item["bufferView"]]["byteLength"] for item in layers)
        if (total > max_bytes or any(max(item["width"], item["height"]) > max_side for item in layers)
                or {c["name"] for c in ext["clips"]} != set(clips)):
            raise ValueError("Baked texture or clip contract failed")
        with dest.open("xb") as target:
            target.write(out.read_bytes())
    return dict(file=str(dest), encoding=ext["encoding"], texture_bytes=total,
                frames=ext["totalFrames"], materials=len(data["materials"]), clips=ext["clips"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cli", type=Path, required=True, help="Installed three-vat/dist/bin.js")
    parser.add_argument("--clip", action="append", required=True, dest="clips")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--encoding", choices=("auto", "rig", "delta"), default="auto")
    parser.add_argument("--max-side", type=int, default=4096)
    parser.add_argument("--max-bytes", type=int, default=64*1024**2)
    print(json.dumps(bake(**vars(parser.parse_args())), indent=2))
