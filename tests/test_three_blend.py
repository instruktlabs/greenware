"""Play a level blend in three.js and count the pixels that change where one level hands over to the next."""
from pathlib import Path

import numpy as np
import pytest

import greenware
from greenware.matrix.engines import engine_path

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = """
import numpy as np
from greenware import Asset, capsule, drop, ellipsoid, simplify

PARAMS = {"checks": 0}


def build(p):
    a = Asset("figure")
    if p.checks:
        dark = (np.arange(512)[:, None] // 32 + np.arange(512) // 32) % 2
        a.material("red", base_map=np.where(dark[..., None], 220, 60).repeat(3, -1).astype(np.uint8))
    else:
        a.material("red", base_color="#B0402A")
    a.material("white", base_color="#E8E8E8")
    body = a.part(ellipsoid(.4, .4, .5), group="body", material="red", at=(0, 0, 1.))
    a.part(capsule(radius=.12, length=.7), group="arm", material="white", at=(.45, 0, 1.))
    a.part(ellipsoid(.07, .07, .07), group="button", material="white", on=body, at=(0, -.4, .1))
    a.levels(4, body=simplify(.4, error=.05), button=drop(2), blend=True)
    return a
"""

PAGE = """async () => {
    const THREE = await import("three");
    const { loadBundle, blendLevels, switchDistances } = await import("/reader/index.js");
    const size = 1080, scene = new THREE.Scene();
    const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
    renderer.setSize(size, size);
    scene.background = new THREE.Color(0x203040);
    const sun = new THREE.DirectionalLight(0xffffff, 3);
    sun.position.set(-1, 2, 3);
    scene.add(sun, new THREE.AmbientLight(0xffffff, .4));
    const asset = await loadBundle(new URL("/bundle/", location.href), "figure.gw.json");
    scene.add(asset);
    const camera = new THREE.PerspectiveCamera(60, 1, .01, 1000);
    // The switch distance is for 1,080 lines over 60 degrees, which is this picture.
    const draw = (away, blend) => {
        camera.position.set(0, 1, 0).addScaledVector(new THREE.Vector3(.3, -.2, 1).normalize(), 1);
        const aim = camera.position.clone().normalize();
        camera.position.copy(aim.multiplyScalar(away));
        camera.lookAt(0, 1, 0);
        camera.updateMatrixWorld();
        asset.updateMatrixWorld(true);
        const at = blendLevels(asset, blend ? camera : near);
        renderer.render(scene, camera);
        const gl = renderer.getContext(), out = new Uint8Array(4 * size * size);
        gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, out);
        return { at, pixels: out, shown: asset.levels.findIndex(l => l.object.visible) };
    };
    const near = new THREE.PerspectiveCamera();
    near.position.set(0, 0, 1e-3);
    near.updateMatrixWorld();
    const rows = [];
    for (const [k, away] of switchDistances(asset.userData.greenware).entries()) {
        for (const blend of [false, true]) {
            const a = draw(away * .99999, blend), b = draw(away * 1.00001, blend);
            let drawn = 0, changed = 0, most = 0;
            for (let i = 0; i < a.pixels.length; i += 4) {
                const d = Math.max(...[0, 1, 2].map(c => Math.abs(a.pixels[i + c] - b.pixels[i + c])));
                const ground = [0, 1, 2].every(c => a.pixels[i + c] === a.pixels[c]);
                drawn += !ground;
                changed += d > 2;
                most = Math.max(most, d);
            }
            rows.push({ k, away, blend, drawn, changed, most, before: a.at, after: b.at, shown: [a.shown, b.shown] });
        }
    }
    const mesh = asset.levels[0].object.getObjectByProperty("isMesh", true);
    draw(switchDistances(asset.userData.greenware)[0] * .5, true);
    return { rows, start: mesh.morphTargetInfluences[0], left: Object.keys(mesh.geometry.attributes),
             copy: asset.clone().levels.length };
}"""


@pytest.mark.engine
@pytest.mark.three
@pytest.mark.parametrize("checks", [0, 1], ids=["plain", "checked texture"])
def test_a_blended_level_change_cannot_be_seen(workspace, checks):
    from greenware.matrix.three import _playwright, serve

    (workspace / "programs" / "figure.gw.py").write_text(PROGRAM, encoding="utf-8")
    built = greenware.build(program="programs/figure.gw.py", params={"checks": checks}, pictures=False)
    site = workspace / "site"
    site.mkdir()
    (site / "check.html").write_text("""<script type="importmap">
    {"imports":{"three":"/three/build/three.module.js","three/addons/":"/three/examples/jsm/"}}
    </script>""")
    server, port = serve({"/reader/": ROOT / "importers/greenware-three", "/three/": ROOT / "node_modules/three",
                          "/app/": site, "/bundle/": Path(built.bundle)})
    try:
        with _playwright()() as pw:
            browser = pw.chromium.launch(executable_path=str(engine_path("three")), headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}/app/check.html")
            data = page.evaluate(PAGE)
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    print(data)
    assert data["start"] == 0.  # half way to the first change nothing has moved yet
    assert not any(name.startswith("_next") for name in data["left"])
    assert len(data["rows"]) == 6
    for sudden, blended in zip(data["rows"][::2], data["rows"][1::2]):
        k = sudden["k"]
        assert blended["k"] == k and sudden["shown"] == blended["shown"] == [k, k + 1]
        assert blended["before"]["level"] == k and blended["before"]["blended"] == pytest.approx(1, abs=2e-3)
        assert blended["after"]["level"] == k + 1 and blended["after"]["blended"] == 0
        assert sudden["changed"] > 0  # the jump this is for
        assert blended["changed"] <= max(2, sudden["changed"] / 40), (sudden, blended)
