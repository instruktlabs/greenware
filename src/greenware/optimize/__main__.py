"""Run as python -m greenware.optimize from the installed environment."""
import argparse
import json
import sys

from greenware.errors import GreenwareError
from greenware.optimize import optimize


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build a standalone browser GLB and a local report.")
    ap.add_argument("--bundle", required=True, help="Full asset or scene folder")
    ap.add_argument("--out", required=True, help="New folder outside the source")
    ap.add_argument("--level", type=int, default=0, help="Asset level, starting at 0")
    ap.add_argument("--profile", choices=("exact", "balanced", "compact"), default="balanced")
    ap.add_argument("--no-meshopt", dest="meshopt", action="store_false", help="Do not require Node or MeshoptDecoder")
    ap.add_argument("--omit-test", action="store_true", help="Remove only the generated diagnostic test motion")
    ap.add_argument("--omit-unused-uvs", action="store_true",
                    help="Remove the texture coordinates and named values that no material map uses")
    ap.add_argument("--max-bytes", type=int, help="Refuse to deliver a larger GLB")
    ap.add_argument("--json", action="store_true", help="Print the complete report")
    args = vars(ap.parse_args(argv))
    as_json = args.pop("json")
    try:
        result = optimize(**args)
    except GreenwareError as exc:
        print(json.dumps(exc.to_json()) if as_json else f"{exc}\n{exc.next}", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(result))
    else:
        print(f"{result['file']}  {result['input_bytes']:,} -> {result['output_bytes']:,} bytes")
        print(f"{result['triangles']:,} triangles, {result['draws']} primitive draws before instancing")
        print(f"{result['rgba_mip_bytes']:,} bytes for unique RGBA8 images with mips")
        print("Requires", ", ".join(result["required"]) or "ordinary glTF 2.0 support")
        print("See report.json for per-map measurements and credit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
