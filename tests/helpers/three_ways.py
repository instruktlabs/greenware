"""Run one operation three ways and compare: the SDK directly, the CLI in a subprocess with --json, and
MCP through FastMCP's in-memory client.

`every_route` always runs all three. `three_ways` runs the SDK alone, and all three when GREENWARE_ALL_ROUTES=1,
which the gate sets (M1-53). tests/test_three_routes.py holds one `every_route` case for each operation."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import subprocess
import sys
from typing import Any

VOLATILE = {"timing_s", "files_sha256", "sheet_sha256"}  # a request's own files differ per run (Blender's pictures, timings)


def _strip(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def blank_steps(obj: Any, at: str = "") -> list[str]:
    """Where an answer holds a refusal with no next step: the top-level error, or one inside a result (a matrix
    engine's). Every refusal names what to do next (M1-23), so every route's answer is held to it here."""
    found = []
    if isinstance(obj, dict):
        error = obj.get("error")
        if isinstance(error, dict) and "code" in error:
            if not isinstance(error.get("next"), str) or not error["next"].strip():
                found.append(f"{at or 'the answer'}: {error.get('code')} has no next step: {error}")
        for k, v in obj.items():
            found += blank_steps(v, f"{at}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found += blank_steps(v, f"{at}[{i}]")
    return found


def _held(body: dict, op: str, route: str) -> dict:
    blank = blank_steps(body)
    assert not blank, f"{route} {op}: " + "\n".join(blank)
    return body


def sdk(op: str, **kw) -> dict:
    import greenware
    from greenware.errors import GreenwareError

    try:
        return _held(getattr(greenware, op)(**kw).model_dump(mode="json"), op, "SDK")
    except GreenwareError as e:
        return _held(e.to_json(), op, "SDK")


def _json_arguments(op: str) -> set[str]:
    """The operation's arguments the CLI takes as JSON text: dicts, and lists of them."""
    import typing

    from greenware.ops.cli import _json_typed
    from greenware.ops.table import load_all

    hints = typing.get_type_hints(load_all()[op].fn)
    return {name for name, ann in hints.items() if name != "return" and _json_typed(ann)}


def cli_args(op: str, **kw) -> list[str]:
    args = [sys.executable, "-m", "greenware", op, "--json"]
    as_json = _json_arguments(op)
    for k, v in kw.items():
        if v is None:
            continue
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            args.append(flag if v else "--no-" + k.replace("_", "-"))
        elif isinstance(v, dict) or k in as_json:
            args += [flag, json.dumps(v)]
        elif isinstance(v, list):
            for item in v:
                args += [flag, str(item)]
        else:
            args += [flag, str(v)]
    return args


def cli_subprocess(op: str, **kw) -> dict:
    proc = subprocess.run(cli_args(op, **kw), capture_output=True, text=True, cwd=os.getcwd(), timeout=900)
    body = json.loads(proc.stdout.strip().splitlines()[-1])
    failed = "error" in body or body.get("ok") is False
    assert proc.returncode == (2 if failed else 0), (proc.returncode, body, proc.stderr[-2000:])
    return _held(body, op, "CLI")


def cli(op: str, **kw) -> dict:
    if os.environ.get("GREENWARE_CLI_SUBPROCESS") == "1":
        return cli_subprocess(op, **kw)
    from greenware.ops import cli as gw_cli
    from greenware.ops import trust as gw_trust

    tokens = cli_args(op, **kw)[3:]
    out, err = io.StringIO(), io.StringIO()
    saved_built = set(gw_trust._built)
    gw_trust._built.clear()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = gw_cli.main(tokens)
            except SystemExit as exc:
                code = 0 if exc.code is None else exc.code if isinstance(exc.code, int) else 1
    finally:
        gw_trust._built.clear()
        gw_trust._built.update(saved_built)
    stdout = out.getvalue().strip()
    body = json.loads(stdout.splitlines()[-1])
    failed = "error" in body or body.get("ok") is False
    assert code == (2 if failed else 0), (code, body, err.getvalue()[-2000:])
    return _held(body, op, "CLI")


_MCP_SERVER = None


async def _mcp(op: str, kw: dict) -> tuple[dict, list]:
    global _MCP_SERVER
    from fastmcp import Client

    from greenware.ops.mcp import server

    if _MCP_SERVER is None:
        _MCP_SERVER = server()
    async with Client(_MCP_SERVER) as client:
        res = await client.call_tool(op, {k: v for k, v in kw.items() if v is not None}, raise_on_error=False)
    texts = [c.text for c in res.content if getattr(c, "type", None) == "text"]
    images = [c for c in res.content if getattr(c, "type", None) == "image"]
    assert res.structured_content is None, "no tool may send structured content"
    body = json.loads(texts[0])
    failed = "error" in body or body.get("ok") is False
    assert res.is_error == failed, body
    return _held(body, op, "MCP"), images


def mcp(op: str, **kw) -> dict:
    return asyncio.run(_mcp(op, kw))[0]


def mcp_with_images(op: str, **kw) -> tuple[dict, list]:
    return asyncio.run(_mcp(op, kw))


LAST_IMAGES: list = []


def all_routes() -> bool:
    return os.environ.get("GREENWARE_ALL_ROUTES") == "1"


def three_ways(op: str, **kw) -> dict:
    """The answer from the SDK; in the gate, checked on all three routes. A test that needs MCP's images calls
    `every_route`."""
    if all_routes():
        return every_route(op, **kw)
    LAST_IMAGES[:] = []
    return _strip(sdk(op, **kw))


def every_route(op: str, before=None, **kw) -> dict:
    """The answer, after checking the SDK, the CLI and MCP all give it. `before` runs ahead of each route, for an
    operation that changes what it is given. MCP's images are kept in LAST_IMAGES, so a test need not run the
    operation a fourth time to see them."""
    ready = before or (lambda: None)
    ready()
    a = sdk(op, **kw)
    ready()
    b = cli(op, **kw)
    ready()
    c, images = mcp_with_images(op, **kw)
    LAST_IMAGES[:] = images
    a, b, c = _strip(a), _strip(b), _strip(c)
    assert a == b, f"SDK and CLI differ for {op}:\nSDK {a}\nCLI {b}"
    assert a == c, f"SDK and MCP differ for {op}:\nSDK {a}\nMCP {c}"
    return a
