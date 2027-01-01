"""Local approvals and the boundary around untrusted data. No Docker daemon is needed here."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import pytest

from greenware.errors import GreenwareError
from greenware.ops import permissions, trust
from greenware.run import isolate
from helpers import three_ways as tw
from test_trust_gate import received, home


def test_command_line_reviews_before_granting_and_can_revoke(received):
    import subprocess
    import sys

    bundle, marker = received

    def decide(*flags):
        proc = subprocess.run(
            [sys.executable, "-m", "greenware", "trust", "--bundle", str(bundle), "--json", *flags],
            capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        assert not marker.exists()
        return json.loads(proc.stdout)

    report = decide()
    assert not report["approved"] and report["imports"] == {"crate.gw.py": ["greenware", "pathlib"]}
    revision = report["revision"]
    assert decide("--revision", revision)["approved"]
    assert not decide("--revision", revision, "--forget")["approved"]
    assert not permissions.trust(bundle=str(bundle)).approved


def test_inspect_binds_exact_files_and_grant_to_the_workspace(received, tmp_path, monkeypatch):
    bundle, marker = received
    seen = permissions.trust(bundle=str(bundle))
    assert seen.runtime.startswith("refused") and not seen.approved
    assert seen.imports[seen.program] == ["greenware", "pathlib"]
    assert not marker.exists()
    with pytest.raises(GreenwareError, match="does not match"):
        permissions.trust(bundle=str(bundle), revision="0" * 64)
    assert not marker.exists()
    grant = permissions.trust(bundle=str(bundle), revision=seen.revision)
    assert grant.approved and grant.runtime == "native"
    assert not marker.exists()
    assert tw.sdk("check", bundle=str(bundle))["ok"] and marker.is_file()
    assert "error" not in tw.sdk("build", program=str(bundle / seen.program))
    assert not trust._built_here(seen.source)
    marker.unlink()
    other = tmp_path / "other"
    assert "error" not in tw.sdk("init", path=str(other))
    # A workspace that carries someone else's approvals file cannot grant itself permission.
    local = Path(".greenware/approvals.json")
    (other / local).write_bytes(local.read_bytes())
    with monkeypatch.context() as m:
        m.chdir(other)
        assert tw.sdk("check", bundle=str(bundle))["error"]["code"] == "UNTRUSTED_PROGRAM"
    assert not permissions.trust(bundle=str(bundle), revision=seen.revision, forget=True).approved
    assert tw.sdk("check", bundle=str(bundle))["error"]["code"] == "UNTRUSTED_PROGRAM"
    assert not marker.exists()


def test_approval_requires_a_valid_signature_and_exact_fingerprint(received):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    bundle, marker = received
    seen = permissions.trust(bundle=str(bundle))
    # A throwaway fixture key generated in memory. No user key is needed.
    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes_raw()
    author = hashlib.sha256(public).hexdigest()
    with pytest.raises(GreenwareError):
        permissions.trust(bundle=str(bundle), author=author)
    signed = private.sign(permissions._DOMAIN + bytes.fromhex(seen.revision))
    path = bundle / "greenware.signature.json"
    path.write_text(json.dumps({"public_key": public.hex(), "signature": signed.hex()}))
    assert permissions.trust(bundle=str(bundle), author=author).approved
    assert not marker.exists()
    assert tw.sdk("check", bundle=str(bundle))["ok"]
    marker.unlink()
    path.write_text(json.dumps({"public_key": public.hex(), "signature": "00" * 64}))
    assert tw.sdk("check", bundle=str(bundle))["error"]["code"] == "BAD_TRUST"
    path.unlink()
    assert tw.sdk("check", bundle=str(bundle))["error"]["code"] == "UNTRUSTED_PROGRAM"
    assert not marker.exists()


def test_absent_docker_cannot_fall_back_to_the_host(received, monkeypatch):
    bundle, marker = received
    path = isolate.config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("sha256:" + "a"*64)
    monkeypatch.setattr(isolate.shutil, "which", lambda *a, **k: None)
    assert tw.sdk("build", program=str(bundle / "crate.gw.py"))["error"]["code"] == "UNTRUSTED_PROGRAM"
    assert tw.sdk("check", bundle=str(bundle))["error"]["code"] == "UNTRUSTED_PROGRAM"
    assert not marker.exists()


def test_an_isolated_build_never_becomes_a_native_grant(received, monkeypatch):
    bundle, marker = received
    original = json.loads((bundle / "crate.parts.json").read_bytes())
    calls = []

    def respond(root, program, params, script, declared):
        assert root != bundle and program.parent == root
        assert {p.name for p in root.iterdir()} == {"crate.gw.py"}
        calls.append(program)
        return {**original, "source": "", "_modules": [], "_observed": {}, "_external": []}

    monkeypatch.setattr(isolate, "configured", lambda: True)
    monkeypatch.setattr(isolate, "run_isolated", respond)
    assert "error" not in tw.sdk("build", program=str(bundle / "crate.gw.py"))
    assert not trust._built_here(original["source"])
    assert tw.sdk("check", bundle="out/crate")["ok"]
    assert len(calls) == 2 and not marker.exists()


def test_docker_settings_only_share_the_temporary_inputs(tmp_path):
    image = "sha256:" + "a"*64
    args = isolate.arguments("fixture", tmp_path, image)
    assert {"--rm", "--read-only", "--pull=never", "--network=none", "--security-opt=no-new-privileges",
            "--cap-drop=ALL", "--user=65534:65534", "--pids-limit=64", "--cpus=1.5", "--memory=1024m",
            "--memory-swap=1024m", "--ipc=none"} <= set(args)
    assert sum(arg == "--mount" for arg in args) == 1
    assert args[args.index("--mount")+1] == f"type=bind,source={tmp_path},target=/request,readonly,bind-recursive=disabled"
    assert image in args
    with pytest.raises(GreenwareError):
        isolate.arguments("fixture", tmp_path, "greenware:latest")


def test_no_remote_docker_endpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCKER_HOST", "tcp://example.invalid:2375")
    monkeypatch.setattr(isolate.shutil, "which", lambda _: str(tmp_path.parent / "docker"))
    with pytest.raises(GreenwareError):
        isolate.docker(tmp_path)


def _frame(raw, data=b""):
    encoded = json.dumps({"ok": raw}).encode()
    return struct.pack("!QQ", len(encoded), len(data)) + encoded + data


@pytest.mark.parametrize("payload", [
    b"", b"short", struct.pack("!QQ", 2**40, 0), struct.pack("!QQ", 1, 2**40),
    _frame(None), _frame({"params": {}}), _frame({"_binary": "bad"}),
    _frame({"_modules": ["../unlisted"], "_external": [], "_observed": {}}),
    _frame({"_modules": [], "_external": [], "_observed": {}, "params": {}, "greenware": "scene-plan-1"}, b"x"),
    _frame({"_modules": [], "_external": [], "_observed": {}, "params": {}, "greenware": "parts-1",
            "parts": [None] * (isolate.LIMITS["parts"] + 1)}),
])
def test_malformed_output_refused_before_drawing(payload):
    with pytest.raises(GreenwareError) as e:
        isolate.decode(payload, {})
    assert e.value.code == "BAD_RECORD"


def test_a_workspace_copy_cannot_grant_itself_native_execution(received):
    from greenware.ops.revisions import revisions_dir
    bundle, marker = received
    seen = permissions.trust(bundle=str(bundle))
    revision = revisions_dir(Path.cwd() / "here") / seen.source
    revision.mkdir(parents=True, exist_ok=True)
    (revision / "revision.json").write_text("{}")
    assert not trust._built_here(seen.source)
    assert tw.sdk("check", bundle=str(bundle))["error"]["code"] == "UNTRUSTED_PROGRAM"
    assert not marker.exists()


def test_locks_require_explicit_preparation_and_bind_exact_requirements(tmp_path, monkeypatch):
    from greenware.run import packages
    monkeypatch.setenv("GREENWARE_BUILT_LIST", str(tmp_path / "owner" / "built.txt"))
    installed = []
    script = {"dependencies": ["example==1.0"]}
    monkeypatch.setattr(packages, "requirements", lambda script, lock, root: lock)
    monkeypatch.setattr(packages, "install", lambda data, *a, **kw: installed.append(data))
    with pytest.raises(GreenwareError) as error:
        packages.locked(script, b"first")
    assert error.value.code == "PACKAGE_LOCK" and not installed
    prepared = packages.locked(script, b"first", prepare=True)
    assert packages.locked(script, b"first") == prepared
    with pytest.raises(GreenwareError):
        packages.locked(script, b"second")
    with pytest.raises(GreenwareError):
        packages.locked({"dependencies": ["other==1.0"]}, b"first")
    assert installed == [b"first"]


def test_reject_non_registry_locks_without_invoking_a_tool(tmp_path, monkeypatch):
    from greenware.run import packages
    monkeypatch.setattr(packages, "_invoke", lambda *a, **kw: pytest.fail("unexpected package command"))
    for lock in (b"", b"[[package]]\nname='example'\nsource={directory='.'}\n",
                 b"[[package]]\nname='example'\nsource={registry='https://pypi.org/simple'}\n"
                 b"wheels=[{url='https://example.invalid/w.whl',hash='sha256:bad'}]"):
        with pytest.raises(GreenwareError) as error:
            packages.requirements({"dependencies": ["example"]}, lock, tmp_path)
        assert error.value.code == "PACKAGE_LOCK"


def test_missing_or_ignored_limits_prevent_container_execution(tmp_path):
    from greenware.run.inside import _check_limits
    caps = {"memory.max": "1073741824", "pids.max": "64", "cpu.max": "150000 100000"}
    for name, value in caps.items():
        (tmp_path / name).write_text(value)
    _check_limits(tmp_path)
    for name, changed in [("memory.max", "max"), ("memory.max", "1073741825"), ("pids.max", "65"),
                          ("cpu.max", "160000 100000"), ("cpu.max", "max 100000")]:
        (tmp_path / name).write_text(changed)
        with pytest.raises((ValueError, RuntimeError)):
            _check_limits(tmp_path)
        (tmp_path / name).write_text(caps[name])


def test_image_enforces_the_actual_package_and_interpreter_versions(tmp_path):
    from greenware.run.inside import _requirements
    path = tmp_path / "example.gw.py"
    for meta in ['dependencies=["numpy<0"]', 'requires-python=">=99"']:
        path.write_text(f"# /// script\n# {meta}\n# ///\n")
        with pytest.raises(ValueError):
            _requirements(path)
    path.write_text('# /// script\n# dependencies=["numpy>0"]\n# ///\n')
    _requirements(path)


def test_direct_trust_is_exact_revocable_and_workspace_local(received, tmp_path, monkeypatch):
    bundle, marker = received
    seen = permissions.trust(bundle=str(bundle))
    program = str(bundle / "crate.gw.py")
    assert "error" not in tw.sdk("build", program=program, trust=True)
    assert marker.exists()
    assert permissions.trust(bundle=str(bundle)).approved
    assert not trust._built_here(seen.source)
    marker.unlink()
    other = tmp_path / "other"
    assert "error" not in tw.sdk("init", path=str(other))
    with monkeypatch.context() as m:
        m.chdir(other)
        assert tw.sdk("build", program=program)["error"]["code"] == "UNTRUSTED_PROGRAM"
    permissions.trust(bundle=str(bundle), revision=seen.revision, forget=True)
    assert tw.sdk("check", bundle=str(bundle))["error"]["code"] == "UNTRUSTED_PROGRAM"
    assert not marker.exists()


@pytest.mark.parametrize("isolated", [True, False])
def test_identical_local_and_received_children_do_not_approve_the_scene(received, monkeypatch, isolated):
    import shutil
    from greenware.ops import revisions

    bundle, marker = received
    local = Path("programs/crate.gw.py")
    local.parent.mkdir(exist_ok=True)
    shutil.copyfile(bundle / local.name, local)
    shutil.copytree(bundle, local.parent / "delivery")
    scene = local.with_name("yard.scene.gw.py")
    scene.write_text("""from greenware import Scene
def build(p):
    s = Scene("yard")
    s.place(s.asset("crate.gw.py"), key="here")
    s.place(s.asset("delivery/crate.gw.py"), key="there", at=(1, 0, 0))
    return s
""", encoding="utf-8")
    if isolated:
        record = json.loads((bundle / "crate.parts.json").read_bytes())
        monkeypatch.setattr(isolate, "configured", lambda: True)
        monkeypatch.setattr(isolate, "run_isolated", lambda *args: {
            **record, "source": "", "_modules": [], "_observed": {}, "_external": []})
    result = tw.sdk("build", program=str(scene), trust=not isolated)
    assert "error" not in result, result
    assert result["placements"] == 2 and len(result["assets"]) == 1
    assert len(marker.read_text().splitlines()) == (1 if isolated else 2)
    assert not trust._built_here(result["source"])
    assert not permissions.trust(bundle="programs/delivery").approved
    history = revisions.revisions_dir(scene.resolve()) / result["source"] / "revision.json"
    assert history.exists() is (not isolated)


def test_locked_packages_require_a_compatible_interpreter():
    from greenware.run import packages
    with pytest.raises(GreenwareError, match="requires-python"):
        packages.locked({"dependencies": ["six"], "requires-python": ">=99"}, b"exact")


def test_declarations_are_checked_before_use():
    from copy import deepcopy
    from greenware import declare
    family = declare.family("rack", height=declare.number(1., .5, 2., suggest=(.8, 1.5)), wheels=True)
    values, table = declare.resolve({**family, "wheels": False, "style": declare.choice("a", ["a", "b"]),
                                     "size": declare.whole(2, 1, 4), "open": declare.toggle(True)}, {})
    isolate._declarations(table, values)
    for path, new in [
        (["params"], []), (["params", "style", "options"], []), (["params", "height", "lowest"], 8),
        (["params", "height", "suggest"], [.8]), (["params", "height", "suggest"], [.8, 9.]),
        (["params", "size", "kind"], "unexpected"), (["params", "open", "value"], False),
        (["families", "rack", "replaced"], {"wheels": {}}), (["families", "rack", "values"], {}),
    ]:
        copy = deepcopy(table)
        dest = copy
        for name in path[:-1]:
            dest = dest[name]
        dest[path[-1]] = new
        raw = {"_declared": copy, "params": values, "_modules": [], "_observed": {}, "_external": []}
        with pytest.raises(GreenwareError) as error:
            isolate.decode(_frame(raw), {})
        assert error.value.code == "BAD_RECORD"


def test_review_never_reads_meshes_and_bounds_metadata_before_opening(received, monkeypatch):
    from greenware.record import received as incoming
    bundle, marker = received
    events = []
    original = Path.open

    def opening(path, *args, **kwargs):
        if path.is_relative_to(bundle):
            events.append(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opening)
    assert permissions.trust(bundle=str(bundle)).program == "crate.gw.py"
    assert not any(k.endswith((".glb", ".bin")) for k in events)
    events.clear()
    monkeypatch.setattr(incoming, "INPUT_BYTES", 32)
    with pytest.raises(GreenwareError):
        permissions.trust(bundle=str(bundle))
    assert not events and not marker.exists()


def test_limit_counts_files_before_opening_any_program(received, monkeypatch):
    from greenware.record import received as incoming
    bundle, marker = received
    monkeypatch.setattr(incoming, "INPUT_COUNT", 1)
    with pytest.raises(GreenwareError):
        permissions.trust(bundle=str(bundle))
    assert not marker.exists()
