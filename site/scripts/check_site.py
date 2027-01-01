"""Exercise the production site over loopback, with native Chromium and no network dependencies.

Supply a new evidence folder and GREENWARE_CHROME. Run through scripts/one_at_a_time.py.
The snapshots cover browser functionality and transfer sizes. No frame timers.
"""
import argparse
import hashlib
import json
import os
import tomllib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright


SITE = Path(__file__).resolve().parents[1]


class Files(SimpleHTTPRequestHandler):
    def guess_type(self, path):
        if path.endswith(".glb.gz"):
            return "application/gzip"
        if path.endswith(".glb"):
            return "model/gltf-binary"
        if path.endswith(".mp4"):
            return "video/mp4"
        if path.endswith(".js"):
            return "text/javascript"
        if path.endswith(".md"):
            return "text/markdown; charset=utf-8"
        return super().guess_type(path)

    def send_error(self, code, message=None, explain=None):
        page = SITE / "build" / "404.html"
        if code == 404 and page.is_file():
            body = page.read_bytes()
            self.send_response(404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().send_error(code, message, explain)

    def log_message(self, *args):
        pass


def check(browser, url, out, mobile):
    size = dict(width=390, height=844) if mobile else dict(width=1440, height=900)
    tag = "touch" if mobile else "desktop"
    context = browser.new_context(viewport=size, is_mobile=mobile, has_touch=mobile,
                                  accept_downloads=True, reduced_motion="reduce")
    page = context.new_page()
    page.set_default_timeout(25000)
    errors, requests, checks, downloads = [], [], [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    def on_console(message):
        if message.type != "error":
            return
        if (message.location.get("url") == url + "/missing-example-route"
                and "404" in message.text and "Failed to load resource" in message.text):
            return  # The deliberate missing page is checked independently below.
        errors.append(message.text[:260])
    page.on("console", on_console)
    page.on("response", lambda r: requests.append((urlsplit(r.url).path, r.status)))
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url + "/") else r.abort())
    snap = lambda name: page.screenshot(path=out / f"{tag}-{name}.png", animations="disabled")
    find = page.locator
    def ready():
        page.wait_for_function("""() => !!document.querySelector('.recovery:not([hidden])')
          || document.querySelector('.metrics')?.textContent.includes(' draws')""")
        assert find(".recovery").is_hidden(), (tag,errors)
    def row(name):
        dimensions=page.evaluate("""() => [innerWidth,document.documentElement.scrollWidth,
            ...Array.from(document.querySelectorAll('dialog[open]'),d=>[d.offsetWidth,d.scrollWidth]).flat()]""")
        assert all(b<=a+1 for a,b in zip(dimensions[::2],dimensions[1::2])), (name,dimensions)
        checks.append(name)
        print(tag,name,flush=True)
    try:
        page.goto(url+"/", wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        initial=list(requests)
        assert not any("/models/" in p or "/graphics-" in p or "/film/" in p for p,s in requests),initial
        row("home")
        assert find('.masthead nav .repo-link').get_attribute('href') == 'https://github.com/instruktlabs/greenware'
        assert find('.masthead nav .repo-link').is_visible()
        for width in ([320, 375, 430, 480] if mobile else [768, 1024, 1280, 1503, 1920]):
            page.set_viewport_size(dict(width=width, height=size['height']))
            assert page.evaluate("""() => {
                const [main,a,b] = [...document.querySelectorAll('.intro .actions a')].map(el => el.getBoundingClientRect())
                const insetLeft = document.querySelector('.intro .text-link svg').getBoundingClientRect().left - main.left
                const insetRight = main.right - document.querySelector('#feature-code span').getBoundingClientRect().right
                return Math.abs(a.width-b.width)<1 && Math.abs(a.top-b.top)<1 &&
                    Math.abs(insetLeft-insetRight)<4 && Math.min(insetLeft,insetRight)>8 &&
                    Math.abs(main.width-a.width-b.width)<1 && document.documentElement.scrollWidth<=innerWidth &&
                    [...document.querySelectorAll('.intro .actions a')].every(el=>el.scrollWidth<=el.clientWidth+1)
            }"""), width
        page.set_viewport_size(size)
        assert find('#inspect-feature').get_attribute('href') == '#view/aurelian/inspect'
        assert find("#name").inner_text()=="Aurelian"
        assert find("#cover").get_attribute("src")=="/stills/aurelian-1600.webp"
        snap("00-home")
        if (SITE / "build/film").is_dir():
            find("#cinema video").evaluate("v => v.muted = true")
            find("#watch").click()
            page.wait_for_function("() => document.querySelector('#cinema video').currentTime > .2")
            video = find("#cinema video")
            assert video.evaluate("v => [v.videoWidth,v.videoHeight]") == ([1080,1920] if mobile else [1920,1080])
            expected = "/film/greenware-" + ("tall" if mobile else "wide") + "-"
            movies = {p for p,s in requests if p.startswith("/film/")}
            assert len(movies) == 1 and movies.pop().startswith(expected), requests
            row("play one film on demand")
            snap("00-film")
            if mobile:
                find("#cinema button").click()
            else:
                page.keyboard.press("Escape")
            page.wait_for_function("""() => {const v = document.querySelector('#cinema video')
                return v.paused && !v.hasAttribute('src') && document.activeElement.id === 'watch'}""")
        else:
            assert find(".intro a[href='#how']").count() == 1
        find('[data-next="-1"]').click()
        if (SITE/"build/library/workshops.json").is_file():
            assert find("#name").inner_text()=="Dove Wash"
            assert find("#inspect-feature").get_attribute('href')=='/dove/'
            find("#cover").evaluate("img=>img.decode()")
            find('[data-next="-1"]').click()
        assert find("#name").inner_text()=="Saltline"
        assert find("#inspect-feature").get_attribute('href')=='/saltline/'
        find("#cover").evaluate("img=>img.decode()")
        find('[data-next="-1"]').click()
        assert find("#name").inner_text()=="Gallery of Tides"
        find('[data-next="1"]').click()
        assert find("#name").inner_text()=="Saltline"
        find('[data-next="1"]').click()
        if (SITE/"build/library/workshops.json").is_file():
            assert find("#name").inner_text()=="Dove Wash"
            assert find("#inspect-feature").get_attribute('href')=='/dove/'
            find('[data-next="1"]').click()
        assert find("#name").inner_text()=="Aurelian"
        find('[data-next="1"]').click()
        assert find("#name").inner_text()=="Bane"
        assert find('#feature-code').get_attribute('href') == '/code/pumpvault/#parts'
        find("#cover").evaluate("img=>img.decode()")
        snap("00-character")
        find('[data-next="1"]').click()
        assert find("#name").inner_text()=="Gallery of Tides"
        find("[data-install]").first.click()
        assert find("#setup code").count()>=3
        version = tomllib.loads((SITE.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        if os.getenv("GREENWARE_SITE_RELEASED") == "1":
            assert f"Greenware {version} from PyPI" in find("#install").inner_text()
        installed = find("#setup code").all_text_contents()
        assert len(installed) == find("#setup button[data-command]").count()
        assert installed[2] == ("python -m pip install greenware" if os.getenv("GREENWARE_SITE_RELEASED") == "1"
                                else f"python -m pip install ./wheels/greenware-{version}-py3-none-any.whl")
        snap("01-install")
        page.keyboard.press("Escape")
        assert find(".intro a[href='/gallery/']").count()==1
        find("#gallery").scroll_into_view_if_needed()
        find('[data-filter="scenes"]').click()
        find(".entry img").first.evaluate("img=>img.decode()")
        row("cards")
        snap("02-scenes")
        find('[data-filter="models"]').click()
        assert find("#collection article").count()==3
        find('[data-filter="all"]').click()
        for key in ("tides", "aurelian","bane"):
            find(f'[data-files="{key}"]').click()
            assert find(".files[open]").count()==1
            if key=="bane":
                assert find('.files [data-copy-example="example:pumpvault"]').count()==1
                assert not find('.file').first.locator('a[target], [data-copy-example]').count()
                snap('03-files')
            if key=="aurelian":
                assert find('.files a[href$="/examples/aurelian"]').count()==2
                assert find('.files [data-copy-example="example:aurelian"]').count()==2
                assert find('.files [data-copy-example="example:berth"]').count()==1
            for link in find("dialog.files [download]").all():
                file=link.get_attribute("href").split("/")[-1]
                if not mobile:
                    with page.expect_download() as download:
                        link.click()
                    artifact=download.value
                    sha=hashlib.sha256(artifact.path().read_bytes()).hexdigest()
                    assert file.endswith(sha[:12]+".glb")
                    downloads.append((file, artifact.suggested_filename, sha))
                    artifact.delete()
            page.keyboard.press("Escape")
        if not mobile: assert len(downloads)==6
        row("downloads")
        find('#browse-examples').click()
        find('#entries details').first.wait_for()
        inventory = json.loads((SITE.parent / 'examples/index.json').read_text('utf8'))['examples']

        def check_group(tag):
            expected = sorted(row['id'] for row in inventory if tag in row['tags'])
            actual = find('#entries [data-example]').evaluate_all(
                "els => els.map(e => e.dataset.example)")
            assert sorted(actual) == expected, (tag, actual)
            return actual

        assert len(check_group('showcase')) == 9
        assert find('#entries img').count()==6
        find('#entries img').last.evaluate('img=>img.decode()')
        snap("04-showcase")
        find('#library input').fill("Bane")
        assert find('#entries details').count() == 2
        assert find('#entries [data-example]').first.get_attribute("data-example") == "example:bane"
        find('#entries [data-example="example:pumpvault"] summary').click()
        assert "environment" in find('#entries').inner_text().lower()
        assert find('#entries a[data-exhibit]').get_attribute("href") == "#view/bane/play"
        find('#entries [data-files]').first.click()
        assert find('dialog[open]').count() == 2
        assert find('[download="bane.glb"]').count() == 1
        page.keyboard.press("Escape")
        assert find('#library').is_visible()
        find('#library input').fill("")
        find('#categories button').nth(1).click()
        lessons = check_group('technique')
        assert len(lessons) == 11 and 'example:frostwater/pioneer' in lessons
        find('#categories button').nth(2).click()
        pieces = check_group('component')
        assert len(pieces) == 94 and 'example:frostwater/pioneer' not in pieces
        assert len(lessons) + len(pieces) == 105
        find('#library input').fill("lion")
        find('#entries summary').first.click()
        assert "example:gallery/lion" in find('#entries').inner_text()
        snap("04-library")
        page.keyboard.press("Escape")
        find('#library').wait_for(state="hidden")
        row('purpose search')
        for i,key in enumerate(("bane","tides","aurelian")):
            href=f'#view/{key}/inspect'
            find(f'.entry a[href="{href}"]').first.click()
            ready()
            views=find('#angles option').all_inner_texts()
            assert len(views)==(13 if key=='tides' else 7),views
            snap(f'1{i}-inspect')
            assert "0 draws · 0 tris" not in find(".metrics").inner_text()
            find('[data-op=chart]').click()
            breakdown = page.evaluate("""() => {
                const read = selector => [...document.querySelectorAll(selector)].map(el =>
                    el.textContent.replaceAll(',', '').match(/[0-9]+/g).map(Number))
                return {
                    total: read('.metrics')[0],
                    objects: read('[data-stats=objects] dt + dd'),
                    splits: read('[data-stats=objects] .draw-split'),
                    passes: read('[data-stats=passes] dd'),
                }
            }""")
            assert [sum(row) for row in breakdown['splits']] == [row[0] for row in breakdown['objects']], breakdown
            assert [sum(col) for col in zip(*breakdown['splits'])] == [row[0] for row in breakdown['passes']], breakdown
            for group in ('objects','passes'):
                assert [sum(column) for column in zip(*breakdown[group])] == breakdown['total'], breakdown
            if key == 'bane':
                assert len(breakdown['objects']) == 3
                for label in ('Main view', 'Shadow map', 'Floor reflection'):
                    assert label in find('[data-stats=objects] .draw-split').first.inner_text()
                assert all(row[0] > 0 for row in breakdown['objects'][:2])
                assert not find('[data-stats=files]').is_visible()
                find('.file-counts summary').click()
                assert '14 draws' in find('[data-stats=files]').inner_text()
                assert '162 draws' in find('[data-stats=files]').inner_text()
                find('.file-counts summary').click()
            print(tag, key, breakdown, flush=True)
            snap(f'1{i}-stats')
            page.keyboard.press("Escape")
            assert find("#viewer").is_visible() and find('.info-board').is_hidden()
            if key=='bane':
                moves=find('#moves option').all_inner_texts()
                assert len(moves)==9
                for move in moves:find('#moves select').select_option(label=move)
                find('#angles select').select_option(label='Open arms')
                assert find('#moves select').input_value()=='Challenge'
            elif key=='tides':
                find('#angles select').select_option(label='South approach')
                if not mobile:
                    page.mouse.move(600,400)
                    page.mouse.down(button='right')
                    page.mouse.move(654,425,steps=5)
                    page.mouse.up(button='right')
                    assert page.evaluate("document.activeElement === document.querySelector('#viewer canvas')")
                    for keypress in ('w','e','q'):
                        page.keyboard.down(keypress)
                        page.wait_for_timeout(150)
                        page.keyboard.up(keypress)
                    assert page.evaluate("!document.pointerLockElement")
            else:
                find('#angles select').select_option(label='Meridian Station')
            page.wait_for_function("() => document.querySelector('.metrics').innerText.includes('draws')")
            page.wait_for_timeout(450)
            snap(f'1{i}-view')
            find('[data-op=down]').click()
            find('dialog.files').wait_for()
            page.keyboard.press("Escape")
            find('[data-op=pause]').click()
            assert find('[data-op=pause]').get_attribute("aria-label")=="Resume motion"
            play = find('[data-op=play]')
            play.tap() if mobile else play.click()
            find('.actor-status').wait_for()
            if mobile:
                find('.shortcuts button').first.tap()
                assert find('.analog').is_visible()
                if key == 'bane':
                    assert find('#more-moves').is_hidden()
                    find('.move-toggle').tap()
                    assert find('#more-moves button:visible').count() == 6
                    snap('10-moves')
                    find('.move-toggle').tap()
                    assert find('#more-moves').is_hidden()
            else:
                page.keyboard.down("w")
                page.wait_for_timeout(680)
                page.keyboard.up("w")
                if key=="bane":
                    assert find('.move-bar kbd:visible').count() == 7
                    page.keyboard.press("Space")
                    page.wait_for_function("() => document.querySelector('.actor-status').textContent==='Jump'")
            snap(f'1{i}-play')
            if mobile:
                assert page.evaluate("!document.pointerLockElement")
            else:
                page.wait_for_function("document.pointerLockElement instanceof HTMLCanvasElement", timeout=3500)
                page.keyboard.press("Escape")
                page.wait_for_function("!document.pointerLockElement")
                assert find("#viewer").is_visible()
                page.wait_for_timeout(300)
                page.mouse.click(size["width"]//2, size["height"]//2)
                page.wait_for_function("document.pointerLockElement instanceof HTMLCanvasElement", timeout=3500)
                page.keyboard.press("Escape")
                page.wait_for_function("!document.pointerLockElement")
                assert find("#viewer").is_visible()
            find('[data-op=help]').click()
            assert find('.info-board').is_visible()
            assert find('#mouse-speed').count() == (0 if mobile else 1)
            snap(f'1{i}-help')
            find('.board-title button').click()
            find('[data-op=reset]').click()
            find('[data-op=inspect]').click()
            row(key+' '+find('.metrics').inner_text())
            find('[data-op=close]').click()
            find('#viewer').wait_for(state='hidden')
        find('#study').scroll_into_view_if_needed()
        page.wait_for_function("() => document.getElementById('sample-label').textContent.includes('3 arches')")
        snap('20-three')
        find('#switch').click()
        page.wait_for_function("() => document.getElementById('sample-label').textContent.includes('6 arches')")
        if mobile:
            assert find('#hull-switch').is_visible()
            rect = find('#sample').bounding_box()
            assert rect['y'] >= -1 and rect['y']+rect['height'] <= size['height']+1, rect
            find('#hull-switch').click()
            page.wait_for_function("() => document.getElementById('sample-label').textContent.includes('3 arches')")
            find('#hull-switch').click()
            page.wait_for_function("() => document.getElementById('sample-label').textContent.includes('6 arches')")
        snap('21-six')
        find('#turntable').click()
        find('#turntable').click()
        find('#toggle').click()
        assert find('#toggle').inner_text()=="3"
        row("program change")
        for dest in find('.destinations button').all():
            dest.click()
            assert dest.inner_text().lower() in find('.handover').inner_text().lower()
        assert find('.destinations button').count()==7
        row("helpers")
        page.goto(url + "/docs/", wait_until="networkidle")
        assert find('.guide-step').count()==6
        assert find('.os-card').count()==3
        row("docs")
        snap("29-docs")
        for slug in ("", "aurelian", "berth", "gallery", "pumpvault", "saltline", "dove"):
            route = "/code/" + (slug + "/" if slug else "")
            page.goto(url + route, wait_until="networkidle")
            page.evaluate("document.fonts.ready")
            assert find("h1").count() == 1
            if slug:
                workshop = SITE.parent / 'examples' / slug
                files = find('.part').evaluate_all("els => els.map(el => [el.querySelector('strong').textContent, el.querySelector('code').textContent])")
                expected = json.loads((workshop.parent/'index.json').read_text())['workshops'][slug]
                # Saltline prints most of its programs and links the longest.
                linked = find('.part-links dt').all_text_contents()
                assert bool(linked) == (slug == 'saltline')
                assert sorted([name for name,_ in files] + linked)==sorted(f for f in expected if f.endswith('.py'))
                for name,text in files:
                    assert text==(workshop/name).read_text(encoding="utf-8"),name
                if slug=='gallery':
                    search=find('.part-filter input')
                    search.fill('lion.gw.py')
                    find('#part-lion-gw-py summary').click()
                    assert find('#part-lion-gw-py code').is_visible()
                    find('#parts').evaluate('el => el.scrollIntoView()')
                    snap("31-parts")
                    search.fill('')
                    page.evaluate('window.scrollTo(0,0)')
                assert find(".code-card pre code").count() >= 3
                assert find("[data-copy-text]:not([hidden])").count() >= 1
                if slug == "aurelian":
                    # Verify single-spaced flex lines (no blank gap) and clean selection without line numbers.
                    gap = page.evaluate("""() => {
                        const ls = document.querySelectorAll('.code-card .code-line');
                        return ls[1].getBoundingClientRect().top - ls[0].getBoundingClientRect().bottom;
                    }""")
                    assert abs(gap) <= 1.5, ("Unexpected code-line vertical gap", gap)
                    copied = page.evaluate("""() => {
                        const code = document.querySelector('.code-card pre code');
                        const sel = window.getSelection();
                        sel.selectAllChildren(code);
                        const text = sel.toString();
                        sel.removeAllRanges();
                        return text;
                    }""")
                    assert "arches = 6\nPARAMS = {" in copied and "11arches" not in copied, repr(copied[:120])
                if slug == "pumpvault":
                    assert "fan art of a third-party character" in page.inner_text("main").lower()
            row("code" + ("-" + slug if slug else ""))
            if slug in ("", "aurelian", "pumpvault"):
                snap("30-code" + ("-" + slug if slug else ""))
        assert not errors, errors
        assert not [(p,s) for p,s in requests if s>=400],requests
        assert len(set(p for p,s in requests if p.endswith('.glb.gz')))==6
        # Every scene with a page of its own is among the scenes, and shows the scene rather than the bare model.
        page.goto(url + "/examples/", wait_until="networkidle")
        pictures = page.evaluate('''() => Object.fromEntries([...document.querySelectorAll('#cards article')].map(
            card => [card.querySelector('a').getAttribute('href'), card.querySelector('img').getAttribute('src')]))''')
        assert {"/saltline/", "/crowd/"} <= set(pictures), pictures
        assert pictures["/saltline/"] == "/stills/saltline-800.webp", pictures
        assert find("#status").text_content() == f"{len(pictures)} scenes", find("#status").text_content()
        find('#cards a[href="/crowd/"] img').evaluate("img => img.decode()")
        snap("31-scenes")
        # The background crowd draws, follows its controls and leaves the page alone.
        page.goto(url + "/examples/#item/example%3Abystanders", wait_until="networkidle")
        assert find("#complete").get_attribute("href") == "/crowd/"
        find("#complete").click()
        page.wait_for_function("document.body.dataset.ready && document.querySelector('#view').textContent")
        assert page.evaluate("document.body.dataset.ready") in ("webgpu", "webgl"), errors
        seen = lambda: page.evaluate("crowdPage.seen()")
        crowd = seen()
        assert crowd["people"] > 100 and crowd["draws"] <= 36, crowd
        snap("32-crowd")
        find("#people").fill("50")
        page.wait_for_function("crowdPage.seen().people <= 50")
        assert find("#many").text_content() == "50"
        find("#pictures").uncheck()
        find("#near").click()
        find("#tour").click()
        assert find("#tour").get_attribute("aria-pressed") == "true"
        find("#far").click()
        assert find("#tour").get_attribute("aria-pressed") == "false"
        row("crowd")
        # Verify branded 404 route and no-JS usability on / and /code/aurelian/.
        resp_404 = page.goto(url + "/missing-example-route", wait_until="networkidle")
        assert resp_404 is not None and resp_404.status == 404
        assert find('a[href="/code/"]').count() >= 1
        assert [(p,s) for p,s in requests if s >= 400] == [("/missing-example-route", 404)]
        assert not errors, errors
        row("404")
        nojs = browser.new_context(viewport=size, is_mobile=mobile, has_touch=mobile,
                                   java_script_enabled=False, reduced_motion="reduce")
        try:
            np = nojs.new_page()
            np.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url + "/") else r.abort())
            np.goto(url + "/", wait_until="load")
            assert np.locator("#collection article").count() >= 2
            assert np.locator('a[href="/code/aurelian/"]').count() >= 1
            np.goto(url + "/code/aurelian/", wait_until="load")
            assert np.locator(".code-card pre code").count() >= 3
            assert np.locator("[data-copy-text]:not([hidden])").count() == 0
            row("no-js")
        finally:
            nojs.close()
    except Exception:
        print('Errors',errors,'requests',requests[-8:],flush=True)
        snap("failure")
        raise
    finally:
        (out/f"{tag}.json").write_text(json.dumps(dict(errors=errors, checks=checks,downloads=downloads,
                responses=requests,initial=initial if checks else []),indent=1))
        context.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--device",choices=["both","desktop","touch"],default="both")
    args=parser.parse_args()
    assert args.label.isidentifier()
    folder=SITE/'.local'/'qa'/args.label
    folder.mkdir(exist_ok=False, parents=True)
    handler=partial(Files,directory=str(SITE/'build'))
    server=ThreadingHTTPServer(('127.0.0.1',0),handler)
    Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(headless=True,executable_path=os.environ['GREENWARE_CHROME'],
                                    args=['--enable-gpu','--ignore-gpu-blocklist'])
            for device in (['desktop','touch'] if args.device=='both' else [args.device]):
                check(browser, "http://127.0.0.1:"+str(server.server_port),folder,device=='touch')
            browser.close()
    finally:
        server.shutdown()
        server.server_close()

if __name__=="__main__":main()
