"""The MCP server: every operation in the table, registered as a FastMCP tool.

Every result comes back as its JSON in text. Tools that draw also send their pictures as images; no
tool sends structured content, since some harnesses replace the text and images with it.
Failures come back with isError set and the failure's JSON: code, message, next.
"""
from __future__ import annotations

import inspect
import json
import typing


def _tool(op):
    from fastmcp.exceptions import ToolError

    fn = op.fn

    def call(**kwargs):
        from greenware.errors import GreenwareError

        try:
            result = fn(**kwargs)
        except GreenwareError as e:
            raise ToolError(json.dumps(e.to_json())) from None
        text = result.model_dump_json()
        failed = getattr(result, "ok", True) is False
        if not op.pictures and not failed:
            return text
        from fastmcp.tools import ToolResult
        from fastmcp.utilities.types import Image
        from mcp.types import TextContent

        content = [TextContent(type="text", text=text)]
        # The bytes the operation took while it held its lock, in the order of `pictures`; a path is read only
        # where an operation gives none. A picture whose bytes could not be taken (None) is not sent.
        images = getattr(result, "_image_bytes", ())
        for i, path in enumerate(getattr(result, "pictures", [])):
            if images and images[i] is None:
                continue
            image = Image(data=images[i], format="png") if images else Image(path=path)
            content.append(image.to_image_content())
        return ToolResult(content=content, is_error=failed)

    call.__name__ = op.name
    call.__doc__ = fn.__doc__
    call.__signature__ = inspect.signature(fn).replace(return_annotation=str)
    call.__annotations__ = typing.get_type_hints(fn) | {"return": str}
    return call


def _as_sent(fn, given: dict) -> dict:
    """The arguments as the SDK would be given them. One conversion stays: a number sent as text ("3") is read as that
    number, alone or in a list of numbers, since some harnesses send every value as text (ops/table.py)."""
    import re

    from greenware.ops.table import _hints, _numbers

    def number(value, kind):
        if isinstance(value, str) and kind is int and re.fullmatch(r"\s*-?[0-9]+\s*", value):
            return int(value)
        if isinstance(value, str) and kind is float:
            try:
                return float(value) if value.strip().lower() not in ("nan", "inf", "-inf", "infinity") else value
            except ValueError:
                return value
        return value

    hints, out = _hints(fn), dict(given)
    for name, value in given.items():
        annotation = hints.get(name)
        kinds = set(typing.get_args(annotation)) or {annotation}
        if isinstance(value, list) and _numbers(annotation) is not None:
            out[name] = [number(v, _numbers(annotation)) for v in value]
        elif int in kinds or float in kinds:
            out[name] = number(value, int if int in kinds else float)
    return out


def _offered():
    """What the server lists: the operations for the workspace's declared targets (ops/targets.py). One that is not
    listed still answers when it is called, so a prompt that names it is not broken by the list."""
    from fastmcp.server.middleware import Middleware

    from greenware.ops.table import load_all
    from greenware.ops.targets import declared

    class Offered(Middleware):
        async def on_list_tools(self, context, call_next):
            ops, names = load_all(), declared().names
            return [t for t in await call_next(context) if t.name not in ops or ops[t.name].offered(names)]

    return Offered()


def _refusals(ops):
    """The table's refusals, on the arguments as sent, before FastMCP converts them: MCP refuses what the SDK refuses
    (ops/table.py), with the same code, message and next step. Where the schema then refuses what the table let
    through (a part or a replacement of the wrong kind), the operation is asked, and its own refusal comes back."""
    import anyio
    from fastmcp.exceptions import ToolError, ValidationError
    from fastmcp.server.middleware import Middleware

    from greenware.ops.table import refusal, unknown_operation

    class Refusals(Middleware):
        async def on_call_tool(self, context, call_next):
            op = ops.get(context.message.name)
            if op is None:
                raise ToolError(json.dumps(unknown_operation(context.message.name, ops).to_json()))
            given = dict(context.message.arguments or {})
            refused = refusal(op.name, op.fn, (), _as_sent(op.fn, given))
            if refused is not None:
                raise ToolError(json.dumps(refused.to_json()))
            try:
                return await call_next(context)
            except ValidationError:
                pass
            # Outside the except block, so a refusal raised here is not chained to pydantic's.
            answer = await anyio.to_thread.run_sync(lambda: _tool(op)(**_as_sent(op.fn, given)))
            from fastmcp.tools import ToolResult
            from mcp.types import TextContent

            return answer if isinstance(answer, ToolResult) else ToolResult(content=[TextContent(type="text", text=answer)])

    return Refusals()


def _register_resources(mcp, *, collection: bool = False) -> None:
    """Expose live guide overview, every packaged SKILL.md, and every linked reference file over MCP.

    The skills are served twice. The Skills extension (io.modelcontextprotocol/skills) lists them for a client that
    loads skills itself, under skill://. Any other client reads the same files as greenware://skills/ resources."""
    from fastmcp.skills import Skill
    from fastmcp.skills.provider import SkillCatalogProvider

    from greenware.guide import list_skills, read_skill, skill_files
    from greenware.guide.catalog import overview_report

    @mcp.resource("greenware://guide/card", name="greenware-grammar-card", mime_type="text/markdown")
    def grammar_card() -> str:
        from greenware.guide.card import card_text

        return card_text()

    @mcp.resource("greenware://guide/overview", name="greenware-guide-overview", mime_type="application/json")
    def guide_overview() -> str:
        return json.dumps(overview_report(), indent=2)

    offered = list_skills(collection=collection, specialists=True)
    mcp.add_provider(SkillCatalogProvider([Skill.from_files(skill_files(info.name)) for info in offered]))
    for info in offered:
        skill_name = info.name

        def _make_reader(name: str, rel: str):
            def _read() -> str:
                return read_skill(name, rel)

            slug = rel.replace("/", "_").replace(".", "_").replace("-", "_")
            _read.__name__ = f"skill_{name.replace('-', '_')}_{slug}"
            return _read

        # Primary skill entry point.
        mcp.resource(
            f"greenware://skills/{skill_name}",
            name=skill_name,
            description=info.description,
            mime_type="text/markdown",
        )(_make_reader(skill_name, "SKILL.md"))

        # Every file inside the skill (SKILL.md and references/*) at its relative path URI so all links resolve.
        for rel in info.files:
            res_name = f"{skill_name}/{rel}"
            mcp.resource(
                f"greenware://skills/{skill_name}/{rel}",
                name=res_name,
                description=f"{skill_name} file: {rel}",
                mime_type="text/markdown",
            )(_make_reader(skill_name, rel))


def _long_answers() -> dict[str, int]:
    """The most characters that discover and source may answer with. Claude Code puts a longer answer than 50,000 in a
    file, unless the tool says that it can be that long. JSON writes a newline or a quote as two characters, so each
    limit is doubled, with room for the fields beside the text."""
    from greenware.guide.catalog import MAX_DETAIL_CHARS
    from greenware.record.limits import LIMITS

    return {"discover": 2 * MAX_DETAIL_CHARS + 10_000, "source": 2 * LIMITS["source_chars"] + 10_000}


def server(everything: bool = False, *, collection: bool = False):
    """The MCP server. It lists the operations for the workspace's declared targets, or every one."""
    from fastmcp import FastMCP

    from greenware import __version__
    from greenware.ops.table import load_all

    mcp = FastMCP("greenware", version=__version__,
                  instructions="Greenware: author any 3D asset as code in Python. Call discover() first for "
                               "the grammar card: every signature on one page. Write programs/<name>.gw.py, "
                               "build it, inspect the sheets and measures, and revise with source() and edit(). "
                               "Find editable programs with discover(kind='example', query='lion') and read their code "
                               "with source(program='example:gallery/lion'). "
                               "Use importers(all_helpers=True) for project helpers. See discover(ids=['api:importers']).")
    from greenware.ops.table import COLLECTION

    # Manual collection actions can copy executable files into an author's programs.
    # Exclude those endpoints from registration, even when listing every other tool.
    ops = {key: op for key, op in load_all(collection=collection).items()
           if key not in COLLECTION or op.mcp}
    long = _long_answers()
    for op in ops.values():
        mcp.tool(_tool(op), name=op.name, output_schema=None,
                 meta={"anthropic/maxResultSizeChars": long[op.name]} if op.name in long else None)
    mcp.add_middleware(_refusals(ops))
    if not everything:
        mcp.add_middleware(_offered())
    _register_resources(mcp, collection=collection)
    return mcp
