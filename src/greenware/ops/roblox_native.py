"""One local Studio process per native observation. Never open a user's place."""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

from greenware.errors import GreenwareError
from greenware.ops.roblox import _literal
from greenware.ops.roblox_asset import cameras, importer, source, verify

_BLANK = (b'<roblox version="4"><Item class="Workspace" referent="RBX1"><Properties/></Item>'
          b'<Item class="Lighting" referent="RBX2"><Properties><token name="Technology">5</token>'
          b'<token name="LightingStyle">1</token></Properties></Item></roblox>')
_OUTPUT = '''local function output(name, data)
	local encoding = game:GetService("EncodingService")
	local text = buffer.tostring(encoding:Base64Encode(data))
	for i=1,#text,1400 do print("GW_OUT " .. name .. " " .. text:sub(i,i+1399)) end
	local sum = encoding:ComputeStringHash(text, Enum.HashAlgorithm.Sha256):gsub(".", function(byte)
		return string.format("%02x", byte:byte())
	end)
	print("GW_END " .. name .. " " .. sum)
end'''
# Destroy only in the private, disposable process, after serialization and capture.
# Some Studio versions otherwise hang at shutdown while releasing live meshes.
_CLEAN = '''local meshes = {}
for _, p in ipairs(workspace:GetDescendants()) do if p:IsA("MeshPart") and p.MeshContent.Object then table.insert(meshes,p.MeshContent.Object) end end
for _, m in ipairs(workspace:GetChildren()) do if m:GetAttribute("GreenwareGeneration") then m:Destroy() end end
task.wait(.2)
for _, mesh in ipairs(meshes) do mesh:Destroy() end
task.wait(.4)'''


def _failed(what):
    return GreenwareError("ENGINE_FAILED", f"Studio {what}",
                          "keep the previous model, then check Studio sign-in and run the script in a blank local place")


def _read_output(log: Path) -> dict[str, bytes]:
    """Only accept the generated script's single framed output, never echoed source."""
    rows, done = {}, set()
    if not log.is_file():
        raise _failed("returned no script output")
    with log.open("rb") as stream:
        for line in stream:
            if line.startswith(b"GW_ERROR "):
                raise _failed(line[9:500].decode("utf-8", "replace").strip())
            if not line.startswith((b"GW_OUT ", b"GW_END ")):
                continue
            try:
                key, data = line[7:].rstrip(b"\r\n").split(b" ", 1)
                if not key.isalnum() and not key.replace(b"_", b"").isalnum():
                    raise ValueError
                if not 0 < len(data) <= 1400:
                    raise ValueError
                label = key.decode("ascii")
                if label in done:
                    raise ValueError
                if line.startswith(b"GW_END "):
                    if label not in rows or data != hashlib.sha256(rows[label]).hexdigest().encode():
                        raise ValueError
                    done.add(label)
                else:
                    rows.setdefault(label, bytearray()).extend(data)
            except ValueError as exc:
                raise _failed("returned a malformed data block") from exc
    if not done or done != rows.keys():
        raise _failed("returned an incomplete data block")
    try:
        return {key: base64.b64decode(value, validate=True) for key, value in rows.items()}
    except ValueError as exc:
        raise _failed("returned damaged data") from exc


def _finished(log, marker):
    if not log.is_file():
        return False
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 2048))
        return marker in stream.read().splitlines()


class _ShutdownFailure(Exception):
    """Windows Studio stalled or reported a breakpoint after a verified local script."""


def _execute(code: str, *, test_place: bytes | None = None, timeout=120,
             timing: dict | None = None) -> dict[str, bytes]:
    deadline = time.monotonic() + timeout
    waits, reasons = [], []
    for attempt in range(2):
        try:
            result = _once(code, test_place=test_place, timeout=timeout, deadline=deadline, waits=waits)
            if timing is not None:
                timing.update(attempts=attempt+1, retry_reasons=reasons, exit_wait_seconds=waits)
            return result
        except _ShutdownFailure as error:
            why = str(error) or "failure"
            if attempt or deadline - time.monotonic() < 10:
                raise _failed(f"stopped on shutdown ({why}). No result was published") from None
            reasons.append("breakpoint" if why == "0x80000003" else "timeout")
            warnings.warn(f"Studio stopped on shutdown ({why}). Discarding that output and rerunning once "
                          "in a fresh local place.", RuntimeWarning, stacklevel=2)


def _once(code: str, *, test_place: bytes | None, timeout: float, deadline: float,
          waits: list[float]) -> dict[str, bytes]:
    """Execute only package-generated code. A test may supply a snapshot it just created."""
    from greenware.ops.roblox_studio_path import studio_path

    studio = studio_path()
    try:
        with tempfile.TemporaryDirectory(prefix="greenware-studio-", ignore_cleanup_errors=True) as tmp:
            scratch = Path(tmp)
            file = scratch / ("local.rbxl" if test_place is not None else "local.rbxlx")
            script, log = scratch / "import.luau", scratch / "output.log"
            marker = "GW_FINISHED " + secrets.token_hex(16)
            file.write_bytes(test_place if test_place is not None else _BLANK)
            script.write_text(_OUTPUT + "\nlocal ok, why = pcall(function()\n"
                              'assert(game.PlaceId == 0 and game.GameId == 0, "Open a local place")\n'
                              + code + "\nend)\n" + _CLEAN
                              + '\nif not ok then print("GW_ERROR " .. tostring(why)) end\n'
                              + f'print("{marker}")\n', encoding="utf-8")
            cmd = [str(studio.resolve()), "--task", "RunScript", "--localPlaceFile", str(file),
                   "--runScriptFile", str(script), "--outputFile", str(log), "--quitAfterExecution"]
            with subprocess.Popen(cmd, cwd=scratch.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as job:
                try:
                    while job.poll() is None and not _finished(log, marker.encode()):
                        if time.monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(cmd, timeout)
                        time.sleep(.2)
                    if not _finished(log, marker.encode()):
                        raise _failed(f"exited {job.returncode} before finishing the script")
                    # Studio can hang in its own shutdown even after the Luau and mesh cleanup have
                    # completed. Bound only our own disposable CLI child. Require all block digests.
                    try:
                        # Count only the exit wait after the script marker, excluding log checks and cleanup.
                        start = time.monotonic()
                        try:
                            status = job.wait(timeout=max(.1, min(15., deadline - start)))
                        finally:
                            waits.append(round(time.monotonic() - start, 6))
                        if status == 0x80000003:
                            _read_output(log)  # only ever retry a complete, error-free script
                            raise _ShutdownFailure("0x80000003")
                        if status:
                            raise _failed(f"exited {job.returncode}")
                    except subprocess.TimeoutExpired:
                        _read_output(log)
                        raise _ShutdownFailure("editor did not close") from None
                    return _read_output(log)
                finally:
                    if job.poll() is None:
                        job.kill()
                        job.wait()
    except subprocess.TimeoutExpired as exc:
        raise GreenwareError("ENGINE_TIMEOUT", f"Studio exceeded {timeout} seconds",
                             "check that the editor can open a blank unpublished place before retrying") from exc
    except OSError as exc:
        raise _failed("could not open the temporary place or save its script output") from exc


def _pictures(rows, work, measured, levels):
    """A complete, independently framed image from the native mesh queries for every camera."""
    from PIL import Image

    from greenware.matrix.sheet import FILE, FAR_FILE, SIZE, VIEWS

    seen = {name: FILE.format(name) for name in VIEWS}
    far = {str(k): FAR_FILE.format(k) for k in range(1, levels)}
    names = {"picture": "picture.png", **seen, **{"far"+k: file for k, file in far.items()}}
    if (not isinstance(measured, list) or len(measured) != len(names)
            or any(not isinstance(row, dict) or row.get("name") != k for k, row in zip(names, measured))):
        raise _failed("did not measure all the requested views")
    for key, row in zip(names, measured):
        data = rows.get(key)
        if data is None or len(data) != SIZE * SIZE * 4:
            raise _failed(f"did not supply a complete {key} image")
        hits, rays = row.get("hits"), row.get("rays")
        if type(hits) is not int or type(rays) is not int or not 0 < hits <= min(rays, SIZE*SIZE):
            raise _failed(f"could not see the asset in the {key} view")
    for key, file in names.items():
        img = Image.frombytes("RGBA", (SIZE, SIZE), rows[key])
        if key == "picture":
            background = Image.new("RGB", img.size, (61, 68, 76))
            background.paste(img, mask=img.getchannel("A"))
            img = background
        img.save(work / file)
    return seen, far


def _verify_draws(measured, plan, roles=None):
    """Distinct levels can have exactly the same outline. Check every mesh behind every image too."""
    for row in measured:
        name = row["name"]
        level = int(name[3:]) if name.startswith("far") else 0
        wanted = {"mesh/" + p["key"]: len(p["indices"])//3 for p in plan["levels"][level]["primitives"]
                  if p["opacity"] > 0 or p["role"] in (roles or {})}
        if row.get("triangles") != wanted or row.get("parts") != len(wanted):
            raise _failed(f"drew the wrong meshes or triangle counts for {name}")


def _compare_far(alpha, masks, level):
    """Keep far_check's own result. Resolve a true pixel-for-pixel reference tie by checked native geometry."""
    import numpy as np
    from greenware.matrix.sheet import FAR_ALLOWED, far_check

    result = far_check(alpha, masks, level)
    same = [i for i, mask in masks.items() if np.array_equal(mask, masks[level])]
    if len(same) > 1:
        result["identical_masks"] = same
        result["matched_by"] = "visible native mesh identities and triangle counts"
    # Use the exact threshold before rounding, even when two references tie.
    seen = alpha > 127
    difference = (seen ^ masks[level]).sum() / max((seen | masks[level]).sum(), 1)
    result["outline_matched_uniquely"] = result["passed"] and len(same) == 1
    result["passed"] = bool(result["nearest"] in same and difference <= FAR_ALLOWED)
    return result


def observe(plan, work: Path, *, bundle=None, roles=None):
    """Collect a private native snapshot plus the requested views. Nothing is read from an existing project."""
    from greenware.matrix.compare import slot_role_names

    roles = roles or {}
    setup = ""
    if roles:
        known = set(slot_role_names(bundle).values())
        if not set(roles).issubset(known):
            raise GreenwareError("BAD_ARGUMENT", "Studio's role list names a role this asset does not use",
                                 "pass the roles from this asset and name a Roblox Enum.Material for each")
        setup = ('local samples = Instance.new("Folder")\nsamples.Name = "GreenwareRoles"\n'
                 'samples.Parent = game:GetService("ReplicatedStorage")\n'
                 'for role, material in pairs(game:GetService("HttpService"):JSONDecode('
                 + _literal(json.dumps(roles)) + ')) do\n'
                 'local part = Instance.new("Part")\npart.Name = role\npart.Material = Enum.Material[material]\n'
                 'part.Parent = samples\nend\n')
    code = setup + importer(plan)
    if bundle is not None:
        from greenware.matrix.sheet import SIZE
        from greenware.view.device import SKY_DIFFUSE, look1_light

        spec = json.dumps(dict(views=cameras(bundle), light=look1_light(), sky_diffuse=SKY_DIFFUSE, size=SIZE),
                          ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        code += (source("roblox_rays.luau") + '\nreceipt.rays=drawStudio(asset,game:GetService("HttpService"):JSONDecode('
                 + _literal(spec) + '))\nreceipt.renderer="Studio EditableMesh raycasts with look-1 light"\n')
    else:
        code += 'output("model", game:GetService("SerializationService"):SerializeInstancesAsync({asset}))\n'
    code += 'output("receipt", buffer.fromstring(game:GetService("HttpService"):JSONEncode(receipt)))\n'
    timing = {}
    rows = _execute(code, timing=timing)
    try:
        observed = json.loads(rows["receipt"])
        checks = verify(plan, observed, roles)
        checks["studio_shutdown"] = timing
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise _failed("returned an incomplete native receipt") from exc
    if bundle is not None:
        views, far = _pictures(rows, work, observed.get("rays"), len(plan["levels"]))
        _verify_draws(observed["rays"], plan, roles)
        observed.update(sheet_views=views, far_views=far, picture="picture.png")
    else:
        saved = rows.get("model", b"")
        if not saved.startswith(b"<roblox!\x89\xff\r\n\x1a\n") or not saved.endswith(b"</roblox>"):
            raise _failed("did not return a complete native model")
        (work / "asset.rbxm").write_bytes(saved)
    (work / "receipt.json").write_text(json.dumps(observed, indent=1, allow_nan=False)+"\n", encoding="utf-8")
    return observed, checks


def _plastic_slots(bundle, plan, receipt, group):
    """Restrict the second reference to plain, opaque slots verified by observe()."""
    slots = {p.get("slot") or p["material"] for p in bundle.sidecar["parts"] if p["group"] == group}
    materials = {m["name"]: m for m in bundle.levels[0][0]["materials"]}
    seen = set()
    for part, row in zip(plan["levels"][0]["primitives"], receipt["levels"][0]["parts"], strict=True):
        slot = part["material"]
        if slot not in slots:
            continue
        mat = materials[slot]
        pbr = mat.get("pbrMetallicRoughness", {})
        # A painted sibling can give every primitive an identity multiplier.
        colors = part.get("colors", [])
        if row.get("paint_count") != len(colors):
            return set()
        if colors and (row.get("neutral_paint") is not True or any(c != [1., 1., 1., 1.] for c in colors)):
            return set()
        if (row.get("surface") != "SmoothPlastic" or row.get("opacity") != 1
                or row.get("base_map") or row.get("project") or mat.get("alphaMode", "OPAQUE") != "OPAQUE"
                or pbr.get("metallicFactor", 1.) != 0 or pbr.get("roughnessFactor", 1.) <= .5
                or any(key.endswith("Texture") for obj in (mat, pbr) for key in obj)
                or any(mat.get("emissiveFactor", []))):
            return set()
        seen.add(slot)
    return seen if seen == slots else set()


def _matches_plastic(actual, alternate):
    from greenware.matrix.sheet import HUE_CHROMA, MIN_PIXELS

    def grey(rgb):
        return max(rgb) - min(rgb) < HUE_CHROMA

    return (actual.get("compared") and alternate.get("compared") and
            actual.get("sample_pixels", 0) >= MIN_PIXELS and
            alternate.get("sample_pixels") == actual["sample_pixels"] and
            alternate.get("engine") == actual["engine"] and grey(actual["engine"]) and
            grey(alternate["sheet"]) and alternate["raw_off"] <= 4.)


def _plastic_check(bundle, plan, receipt, work, pictures, faults, bound):
    """Keep the authored result. Test only whether the fixed roughness explains a hue-only fault."""
    from dataclasses import replace
    from greenware.matrix.sheet import PICTURE_ALLOWED, compare_pictures, draw_reference, view_faults

    candidates, slots, original = [], set(), []
    for name, view in pictures.get("views", {}).items():
        original.extend(view_faults(name, "roblox", view))
        remaining = dict(view, parts=dict(view["parts"]))
        for group, part in view["parts"].items():
            if (part.get("hue_off") or 0) <= PICTURE_ALLOWED["hue"]:
                continue
            eligible = _plastic_slots(bundle, plan, receipt, group)
            if not eligible:
                return None
            slots.update(eligible)
            candidates.append((name, group, part))
            remaining["parts"][group] = dict(part, hue_off=None)
        if view_faults(name, "roblox", remaining):
            return None
    if not candidates or original != faults:
        return None

    doc, primitives = bundle.levels[0]
    materials = [
        dict(m, pbrMetallicRoughness=dict(m["pbrMetallicRoughness"], roughnessFactor=.5))
        if m["name"] in slots else m for m in doc["materials"]
    ]
    model = replace(bundle, levels=[(dict(doc, materials=materials), primitives), *bundle.levels[1:]])
    try:
        bad, alternate = compare_pictures("roblox", receipt, work, draw_reference(model), model, project_slots=bound)
    except (GreenwareError, OSError, ValueError):
        return None
    if bad:
        return None
    matches = []
    for name, group, actual in candidates:
        other = alternate["views"][name]["parts"].get(group, {})
        if not _matches_plastic(actual, other):
            return None
        matches.append(dict(view=name, part=group, measured=actual["engine"],
                            reference=other["sheet"], raw_off=other["raw_off"]))
    return dict(original_mismatches=faults, roughness=.5, matches=matches,
                message="Warning: Studio SmoothPlastic loses authored roughness. Verified the native tint "
                        "and matched the low-chroma rendering at roughness 0.5. Original sheet readings follow.")


def matrix_report(bundle, work, out, roles, sheet):
    """Verify Studio's native model, then use the same reference views and tolerances as the five GLB readers."""
    import numpy as np
    from PIL import Image

    from greenware.matrix.compare import slot_role_names
    from greenware.matrix.sheet import compare_pictures, far_masks
    from greenware.ops.matrix import EngineReport, _reference, _sha256
    from greenware.ops.paths import shown
    from greenware.ops.roblox_asset import asset_plan

    start = time.monotonic()
    plan = asset_plan(bundle)
    receipt, checks = observe(plan, work, bundle=bundle, roles=roles)
    checks["bound"] = {slot: roles[role] for slot, role in slot_role_names(bundle).items() if role in (roles or {})}
    reference = _reference(bundle, sheet)
    bad, checks["pictures"] = compare_pictures("roblox", receipt, work, reference, bundle,
                                               project_slots=frozenset(checks["bound"]))
    if bad:
        qualified = _plastic_check(bundle, plan, receipt, work, checks["pictures"], bad, frozenset(checks["bound"]))
        if qualified:
            checks["smooth_plastic"] = qualified
            bad = []
    if receipt["far_views"]:
        masks = far_masks(bundle)
        checks["far"] = []
        for level, filename in receipt["far_views"].items():
            with Image.open(work / filename) as img:
                check = _compare_far(np.asarray(img)[..., 3], masks, int(level))
            checks["far"].append(check)
            if not check["passed"]:
                bad.append(f"pictures: Studio far level {level} differs by {check['outline']:.1%} and "
                           f"looks nearest to level {check['nearest']}")
    picture = (work / "picture.png").read_bytes()
    digests = {"receipt": _sha256((work / "receipt.json").read_bytes()), "picture": _sha256(picture)}
    return EngineReport(engine="roblox", ok=not bad, engine_version=receipt["engine_version"],
                        importer=receipt["schema"], frame="Y up, front +Z, 0.28 metres per stud",
                        receipt=shown(out / "receipt.json"), picture=shown(out / "picture.png"),
                        renderer=receipt["renderer"], skipped=receipt["skipped"], mismatches=bad, checks=checks,
                        files_sha256=digests, timing_s=round(time.monotonic()-start, 2)), picture


def prepare(bundle, run, *, combine_flat: bool = False, keep_separate: list[str] | None = None):
    """Publish each checked model together with its own native receipt, never over an earlier one."""
    from greenware.bundle.read import open_bundle
    from greenware.ops.paths import shown
    from greenware.ops.roblox import RobloxPreview, _write_script
    from greenware.ops.roblox_asset import asset_plan, combine_flat_plan

    with open_bundle(bundle, runtime=True) as current:
        plan = asset_plan(current)
        before_parts = None
        if combine_flat:
            before_parts, _ = combine_flat_plan(plan, keep_separate=set(keep_separate or ()))
        levels = plan["levels"]
        path = _write_script(current.path, 0, importer(plan).encode("utf-8"))
        result = RobloxPreview(
            editable=True, asset=current.asset, bundle_generation=current.generation, level=0, levels=len(levels),
            mesh_parts=sum(v["mesh_parts"] for v in levels),
            mesh_parts_before=before_parts,
            triangles=sum(len(p["indices"]) // 3 for v in levels for p in v["primitives"]),
            script=shown(path), skipped=plan["skipped"])
        if run:
            try:
                with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                    work = Path(folder) / "pending"
                    work.mkdir()
                    observed, _ = observe(plan, work)
                    out = path.with_name(f"{path.stem}-{Path(folder).name}")
                    work.rename(out)
            except OSError as exc:
                raise GreenwareError("BUNDLE_WRITE_FAILED", "could not save the editable model and receipt",
                                     "check access to the bundle's roblox folder and retry") from exc
            result.native_receipt = shown(out / "receipt.json")
            result.model = shown(out / "asset.rbxm")
            result.studio_version = observed["engine_version"]
        return result
