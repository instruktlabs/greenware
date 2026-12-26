"""Validate Greenware's packaged Agent Skills.

Checks:
- YAML frontmatter keys (strict allowlist; rejects unauthorized `license` while licence is reserved)
- Name/folder match, description length
- LF-only line endings across all skill and reference files
- Valid UTF-8 with no wrongly decoded characters in any file: no U+FFFD, and none of the usual UTF-8 bytes read
  as cp1252 (an apostrophe that shows as a-circumflex, euro sign, trade mark)
- SKILL.md size budgets (<= 500 lines, <= 16,000 chars)
- Zero duplicate files across skills
- Valid local relative reference links
- No hardcoded client-specific tool prefixes (`mcp__`)
- Every `greenware ...` command line a skill shows is one the installed command line accepts: the operation exists
  and so does every option, and no option's name stands as another option's value (`--sides front parts lid`)
- Every SKILL.md starts, in its first section, with the check that the workspace's own Greenware answers
  (`discover(capabilities=True)` and `greenware discover --capabilities`, whose `workspace` names the root, and
  what to do and tell the user when nothing answers)
- Every example program a skill shows (each fenced `python` or `py` block) builds. A scene's builds beside the
  document's other programs, the assets it places
- Every `greenware picture` command the same document shows for an example program's bundle (`out/<its asset>`)
  draws: it is run on the bundle just built, and must write its picture and its cameras file
- Every `greenware check --against` shown for an example's original bundle returns the name changes shown
  in the next line's `# Expected name_changes: ...` JSON comment
- Every worked refusal (a fenced `refusal` block: `$ greenware ...` refused, its `CODE: message` and `next: ...`
  lines as printed, then `$ greenware ...` corrected) holds: run where the document's example program was built,
  the first command exits 2 and prints exactly those two lines, and the corrected one is accepted and runs
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / "src" / "greenware" / "guide" / "skills"
MAX_LINES = 500
MAX_CHARS = 16_000
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
ALLOWED_FRONTMATTER_KEYS = {"name", "description", "metadata"}
FENCE_RE = re.compile(r"^```([\w-]*)[ \t]*\n(.*?)^```", re.M | re.S)
INLINE_COMMAND_RE = re.compile(r"`(greenware [^`\n]+)`")
NAME_COMPARISON_RE = re.compile(r"^(greenware check [^\n]+)\n# Expected name_changes: ([^\n]+)$", re.M)
SHELL_FENCES = {"", "sh", "bash", "shell", "console", "powershell", "pwsh", "text"}
ASSET_RE = re.compile(r"""Asset\(\s*["']([A-Za-z0-9_]+)["']""")
SCENE_RE = re.compile(r"""\bScene\(\s*["']([A-Za-z0-9_]+)["']""")


# UTF-8 bytes read as cp1252 leave a lead letter (A-tilde, A-circumflex, a-circumflex ...) followed by the cp1252
# rendering of a continuation byte: a euro sign, a dagger, a trade mark, a no-break space and so on.
CONTINUATION = "".join(bytes([b]).decode("cp1252", errors="ignore") for b in range(0x80, 0xC0))
MOJIBAKE_RE = re.compile(f"[\u00c2-\u00f4][{re.escape(CONTINUATION)}]")


def bad_characters(raw: bytes) -> str | None:
    """Why a file's bytes hold wrongly decoded text, or None."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return f"is not valid UTF-8 ({exc.reason} at byte {exc.start})"
    if "\ufffd" in text:
        return f"contains U+FFFD at line {text[:text.index(chr(0xfffd))].count(chr(10)) + 1}"
    found = MOJIBAKE_RE.search(text)
    if found:
        return f"contains wrongly decoded text {found.group()!r} at line {text[:found.start()].count(chr(10)) + 1}"
    return None


def command_lines(text: str) -> list[str]:
    """Every `greenware ...` command a document shows: in a shell block, or inline in backticks."""
    found = []
    for lang, body in FENCE_RE.findall(text):
        if lang.lower() in SHELL_FENCES:
            found += [line.strip().removeprefix("$ ") for line in body.splitlines()
                      if line.strip().removeprefix("$ ").startswith("greenware ")]
    outside = FENCE_RE.sub("", text)
    found += INLINE_COMMAND_RE.findall(outside)
    return found


def swallowed_option(tokens: list[str]) -> str | None:
    """A list option takes every word after it, so a later option written without its dashes
    (`--sides front left parts lid`) becomes a value. In a skill's line that is always a mistake. Only a list option
    swallows words: after an option of one value (`--name views`, `--query ids`) the word is that value. After a list
    option a word that is an option's name is flagged even where it could be a value (`--gap body level`, a group
    called level): a skill's line should not be read two ways."""
    import inspect
    import typing

    from greenware.ops import cli
    from greenware.ops.table import load_all

    op = load_all().get(tokens[0]) if tokens else None
    if op is None:
        return None
    names = {n for p in inspect.signature(op.fn).parameters for n in (p, p.replace("_", "-"))}
    hints = typing.get_type_hints(op.fn)
    lists = {f"--{p.replace('_', '-')}" for p, hint in hints.items()
             if p != "return" and (cli._list_item(hint) is not None or cli._object_list(hint))}
    flag = None
    for t in tokens[1:]:
        if t.startswith("--"):
            flag = t.split("=")[0]
        elif flag in lists and t in names and t != flag[2:]:
            return f"{flag} takes {t!r} as a value: write --{t} if it is an option"
    return None


def command_error(line: str, app) -> str | None:
    """Why the installed command line would not accept this command, or None when it would."""
    try:
        tokens = shlex.split(line)[1:]
    except ValueError as exc:
        return f"cannot be read as a command ({exc})"
    stray = [t for t in tokens if t in ("|", ">", ">>", "&&", "||", ";")]
    if stray:
        return f"shows more than one command ({stray[0]}); a skill's command line is one greenware command"
    from greenware.ops.cli import plain_examples

    tokens = plain_examples(tokens)  # `greenware examples lion`, as the command line itself reads it
    try:
        app.parse_args(tokens, print_error=False, exit_on_error=False)
    except Exception as exc:  # Cyclopts raises its own error types for an unknown command or option
        return " ".join(str(exc).split())[:200]
    swallowed = swallowed_option(tokens)
    if swallowed:
        return swallowed
    # Parsing is not all: the command line converts lists and JSON itself. Run the command with the operation
    # stubbed out, so a value it would refuse (`--distances near`, `--params '{seed: 2}'`) is caught here.
    import contextlib
    import io

    from greenware.ops import cli

    said, real = io.StringIO(), cli._run
    cli._run = lambda fn, as_json, kwargs: 0
    try:
        with contextlib.redirect_stderr(said), contextlib.redirect_stdout(said):
            code = cli.main(tokens)
    except SystemExit as exc:
        code = exc.code
    finally:
        cli._run = real
    if code:
        return " ".join(said.getvalue().split())[:200] or f"the command line refuses it (exit {code})"
    return None


def example_programs(text: str) -> list[str]:
    """Every Python example in the document, including a malformed example without build."""
    return [body for lang, body in FENCE_RE.findall(text)
            if lang.lower() in ("python", "py")]


def worked_refusals(text: str) -> list[str]:
    """The worked refusals a document shows: fenced `refusal` blocks."""
    return [body for lang, body in FENCE_RE.findall(text) if lang.lower() == "refusal"]


def refusal_shape(body: str) -> tuple[list[str], list[str], list[str]] | str:
    """(refused command, the two lines it prints, corrected command) of a worked refusal, or why it is not one."""
    lines = [line.rstrip() for line in body.splitlines() if line.strip()]
    if len(lines) != 4 or not lines[0].startswith("$ greenware ") or not lines[3].startswith("$ greenware "):
        return ("a worked refusal is four lines: `$ greenware ...` refused, `CODE: message`, `next: ...`, "
                "`$ greenware ...` corrected")
    if not re.match(r"^[A-Z_]+: ", lines[1]) or not lines[2].startswith("next: "):
        return "its second line is `CODE: message` and its third `next: ...`, as the command line prints them"
    try:
        return shlex.split(lines[0][2:])[1:], lines[1:3], shlex.split(lines[3][2:])[1:]
    except ValueError as exc:
        return f"cannot be read as commands ({exc})"


def _run_cli(arguments: list[str], ws: Path) -> tuple[int, str, str]:
    """Run one CLI command in `ws`, reusing the current Python interpreter and warm render worker."""
    from greenware.ops import cli as gw_cli
    from greenware.ops import trust as gw_trust

    prev_cwd = os.getcwd()
    saved_built = set(gw_trust._built)
    gw_trust._built.clear()
    out, err = io.StringIO(), io.StringIO()
    os.environ.setdefault("GREENWARE_TEST_REUSE_CHILD", "1")
    try:
        os.chdir(ws)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = gw_cli.main(list(arguments))
            except SystemExit as exc:
                code = 0 if exc.code is None else exc.code if isinstance(exc.code, int) else 1
    finally:
        os.chdir(prev_cwd)
        gw_trust._built.clear()
        gw_trust._built.update(saved_built)
    return int(code or 0), out.getvalue(), err.getvalue()


def refusal_error(body: str, ws: Path) -> str | None:
    """Why a worked refusal does not hold when run in this folder, or None when it does: the refused command exits 2
    and prints exactly the lines shown, and the corrected command runs."""
    shape = refusal_shape(body)
    if isinstance(shape, str):
        return shape
    refused, printed, corrected = shape

    code, stdout, stderr = _run_cli(refused, ws)
    if code != 2:
        return f"`greenware {shlex.join(refused)}` is not refused (exit {code})"
    if stderr.splitlines() != printed:
        return (f"`greenware {shlex.join(refused)}` prints {stderr.strip()!r}, not the lines shown "
                f"{chr(10).join(printed)!r}")
    code, stdout, stderr = _run_cli([*corrected, "--json"], ws)
    if code != 0:
        return f"the corrected `greenware {shlex.join(corrected)}` does not run: {stdout.strip()[-200:]}"
    return None


def example_file(program: str) -> str | None:
    """The file an example belongs in, by the name of its asset or its scene."""
    scene, asset = SCENE_RE.search(program), ASSET_RE.search(program)
    return f"{scene.group(1)}.scene.gw.py" if scene else f"{asset.group(1)}.gw.py" if asset else None


def example_error(program: str, commands: list[str] = (), refusals: list[str] = (),
                  name_comparisons: dict[str, str] | None = None, beside: list[str] = ()) -> str | None:
    """Build an example and verify its shown pictures, name comparison and worked refusals. A scene's example has
    the document's other programs `beside` it."""
    file = example_file(program)
    if not file:
        return "its Asset(...) has no plain name"
    asset = file.removesuffix(".gw.py").removesuffix(".scene")

    def answer(arguments: list[str], ws: Path):
        code, stdout, stderr = _run_cli([*arguments, "--json"], ws)
        try:
            return json.loads(stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            return {"error": {"code": f"exit {code}", "message": "it printed no result: "
                                                                 + stderr.strip()[-200:]}}

    # On Windows a command's render worker can outlive it for a moment, with this folder as its working folder.
    # The folder is then left for the system to clear: that is not a fault in a skill.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        # Windows TEMP may use an 8.3 alias. Start in the physical folder so
        # export's no-links check sees the same path as the build.
        ws = Path(tmp).resolve(strict=True)
        (ws / "programs").mkdir()
        for text in (*(beside if file.endswith(".scene.gw.py") else ()), program):
            (ws / "programs" / (example_file(text) or "unnamed.py")).write_text(text, encoding="utf-8", newline="\n")
        built = answer(["build", "--program", f"programs/{file}"], ws)
        if built.get("error"):
            return f"{built['error'].get('code')}: {built['error'].get('message')}"
        if built.get("warnings"):
            return f"builds with warnings: {built['warnings']}"
        # Run an example's build, inspection and comparison commands in the order shown.
        for line in commands:
            tokens = shlex.split(line)[1:]
            if tokens[:1] == ["build"] and f"programs/{file}" in tokens:
                rebuilt = answer(tokens, ws)
                if rebuilt.get("error") or rebuilt.get("warnings"):
                    return f"`{line}` failed: {rebuilt.get('error') or rebuilt.get('warnings')}"
                continue
            if tokens[:1] == ["source"] and f"out/{asset}" in tokens and "--history" in tokens:
                trail = answer(tokens, ws)
                if not trail.get("history") or trail["history"][-1]["source"] != built["source"]:
                    return f"`{line}` did not identify the example's source revision"
                continue
            if tokens[:1] == ["export"] and f"out/{asset}" in tokens and "--runtime" in tokens:
                sent = answer(tokens, ws)
                if sent.get("error"):
                    return f"`{line}` failed: {sent['error']}"
                if not sent.get("runtime") or sent.get("fingerprint") != built["fingerprint"]:
                    return f"`{line}` did not deliver the example's runtime copy"
                folder = ws / sent["bundle"]
                if list(folder.rglob("*.py")) or not list(folder.glob("*.glb")):
                    return f"`{line}` left a program or omitted the geometry"
                continue
            if tokens[:1] == ["measure"] and f"out/{asset}" in tokens and "--gap" in tokens:
                measured = answer(tokens, ws)
                if measured.get("error") or not measured.get("gap"):
                    return f"`{line}` did not measure its two groups"
                continue
            if tokens[:1] == ["check"] and f"out/{asset}" in tokens and "--against" in tokens:
                expected_json = (name_comparisons or {}).get(line)
                if expected_json is None:
                    return f"`{line}` is missing its expected name_changes result"
                try:
                    expected = json.loads(expected_json)
                except json.JSONDecodeError:
                    return f"`{line}` has an invalid expected name_changes JSON comment"
                compared = answer(tokens, ws)
                if not isinstance(expected, list) or not compared.get("ok") or compared.get("name_changes") != expected:
                    actual = compared.get("error") or compared.get("name_changes")
                    return f"`{line}` expected name_changes {expected!r}, got {actual!r}"
                continue
            if tokens[:1] != ["picture"] or f"out/{asset}" not in tokens:
                continue
            drawn = answer(tokens, ws)
            if drawn.get("error"):
                return f"`{line}` does not draw: {drawn['error'].get('code')}: {drawn['error'].get('message')}"
            if not all((ws / path).is_file() for path in [*drawn["pictures"], drawn["cameras"]]):
                return f"`{line}` wrote no picture"
        # A worked refusal on this bundle, run where it was built.
        for body in refusals:
            if f"out/{asset}" in body:
                why = refusal_error(body, ws)
                if why:
                    return f"a worked refusal does not hold: {why}"
    return None


WORKSPACE_CHECK = ("discover(capabilities=True)", "`greenware discover --capabilities`")


def first_section(body: str) -> str:
    """A skill's text up to the end of its first `## ` section: its title, its opening, and that section."""
    sections = re.split(r"^(?=## )", body, flags=re.M)
    return "".join(sections[:2])


def workspace_check_error(body: str) -> str | None:
    """Why a skill does not start with the check that the workspace's own Greenware answers, or None when it does:
    its first section makes the capabilities call on both routes, names the `workspace` to compare, and says what to
    do when another folder or nothing answers, and to tell the user. The command it shows is checked with the
    others. (The checker no longer asks for a Workflow heading or one exact phrase.)"""
    head = first_section(body)
    missing = [c for c in WORKSPACE_CHECK if c not in head]
    if missing:
        return f"does not start with the workspace check: its first section lacks {', '.join(missing)}"
    if "`workspace`" not in head or "nothing" not in head or "command line" not in head:
        return ("its workspace check must name the answer's `workspace`, and say what to do when nothing answers: "
                "use the command line from this folder")
    if "tell the user" not in head:
        return "its workspace check must say to tell the user when MCP cannot answer"
    return None


def _frontmatter(raw: str) -> tuple[dict[str, str], str]:
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if len(lines) < 3 or lines[0] != "---":
        raise ValueError("missing YAML frontmatter opening '---'")
    end = None
    for i in range(1, len(lines)):
        if lines[i] == "---":
            end = i
            break
    if end is None:
        raise ValueError("missing YAML frontmatter closing '---'")
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if ":" in line and not line.startswith((" ", "\t", "-")):
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, "\n".join(lines[end + 1 :])


def check_skills(skills_dir: Path = SKILLS_DIR) -> list[str]:
    """Return a list of validation errors (empty means all packaged skills pass)."""
    errors: list[str] = []
    if not skills_dir.is_dir():
        return [f"skills directory missing: {skills_dir}"]
    skill_dirs = sorted(p for p in skills_dir.iterdir() if p.is_dir())
    if not skill_dirs:
        return ["no skills found under src/greenware/guide/skills/"]
    seen_hashes: dict[str, Path] = {}
    from greenware.ops import cli

    app = cli.app()
    for sdir in skill_dirs:
        skill_md = sdir / "SKILL.md"
        if not skill_md.is_file():
            errors.append(f"{sdir.name}: missing SKILL.md")
            continue
        for member in sorted(sdir.rglob("*")):
            if not member.is_file():
                continue
            rel = member.relative_to(skills_dir).as_posix()
            raw_bytes = member.read_bytes()
            if b"\r" in raw_bytes:
                errors.append(f"{rel}: contains CR/CRLF line endings (LF-only required)")
            wrong = bad_characters(raw_bytes)
            if wrong:
                errors.append(f"{rel}: {wrong}")
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest in seen_hashes:
                other = seen_hashes[digest].relative_to(skills_dir).as_posix()
                errors.append(f"{rel}: duplicate content identical to {other}")
            else:
                seen_hashes[digest] = member
            member_text = raw_bytes.decode("utf-8")
            if "mcp__" in member_text:
                errors.append(f"{rel}: contains client-specific MCP tool prefix 'mcp__'")
            if member.suffix == ".md":
                commands = command_lines(member_text)
                for line in commands:
                    why = command_error(line, app)
                    if why:
                        errors.append(f"{rel}: the command `{line}` is not accepted: {why}")
                refusals = worked_refusals(member_text)
                name_comparisons = dict(NAME_COMPARISON_RE.findall(member_text))
                programs = example_programs(member_text)
                for program in programs:
                    why = example_error(program, commands, refusals, name_comparisons, programs)
                    if why:
                        errors.append(f"{rel}: an example program does not build cleanly: {why}")
                built = {m.group(1) for m in map(ASSET_RE.search, programs) if m}
                for body in refusals:
                    shape = refusal_shape(body)
                    if isinstance(shape, str):
                        errors.append(f"{rel}: a worked refusal is not written as one: {shape}")
                        continue
                    why = command_error(shlex.join(["greenware", *shape[2]]), app)
                    if why:
                        errors.append(f"{rel}: a worked refusal's corrected command is not accepted: {why}")
                    if not any(f"out/{asset}" in body for asset in built):  # on no example's bundle: run on its own
                        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                            why = refusal_error(body, Path(tmp).resolve(strict=True))
                        if why:
                            errors.append(f"{rel}: a worked refusal does not hold: {why}")
        text = skill_md.read_bytes().decode("utf-8")
        line_count = len(text.split("\n"))
        if line_count > MAX_LINES:
            errors.append(f"{sdir.name}/SKILL.md: {line_count} lines exceeds budget of {MAX_LINES}")
        if len(text) > MAX_CHARS:
            errors.append(f"{sdir.name}/SKILL.md: {len(text)} chars exceeds budget of {MAX_CHARS}")
        try:
            meta, body = _frontmatter(text)
        except ValueError as exc:
            errors.append(f"{sdir.name}/SKILL.md: {exc}")
            continue
        why = workspace_check_error(body)
        if why:
            errors.append(f"{sdir.name}/SKILL.md: {why}")
        extra_keys = set(meta) - ALLOWED_FRONTMATTER_KEYS
        if extra_keys:
            errors.append(f"{sdir.name}/SKILL.md: disallowed frontmatter keys {sorted(extra_keys)}")
        name = meta.get("name", "")
        if name != sdir.name or not NAME_RE.fullmatch(name):
            errors.append(f"{sdir.name}/SKILL.md: frontmatter name {name!r} must match folder name {sdir.name!r}")
        desc = meta.get("description", "")
        if not desc or len(desc) < 20:
            errors.append(f"{sdir.name}/SKILL.md: frontmatter description missing or too short")
        if len(desc) > 1024:
            errors.append(f"{sdir.name}/SKILL.md: frontmatter description exceeds 1024 chars")
        for lineno, line in enumerate(body.splitlines(), start=1):
            for target in LINK_RE.findall(line):
                if target.startswith(("http://", "https://", "#")):
                    continue
                resolved = (sdir / target).resolve()
                if not resolved.is_file() or not resolved.is_relative_to(sdir.resolve()):
                    errors.append(f"{sdir.name}/SKILL.md:{lineno}: broken reference link {target!r}")
    return errors


def main() -> int:
    errors = check_skills()
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    from greenware.guide import list_skills

    starters = {info.name for info in list_skills()}
    packaged = {info.name for info in list_skills(collection=True)}
    if packaged != {p.name for p in SKILLS_DIR.iterdir() if p.is_dir()} or not starters <= packaged:
        print("ERROR: The installed skill list differs from the validated folders.")
        return 1
    print(f"OK: {len(starters)} Greenware skills validated for a new workspace (frontmatter, LF-only, budgets, deduplication, links, "
          "commands, example programs).")
    model_workflows = {info.name for info in list_skills(specialists=True)} - starters
    print("Also validated for collections: " + ", ".join(sorted(packaged - starters - model_workflows)))
    print("Also validated for rigging and topology: " + ", ".join(sorted(model_workflows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
