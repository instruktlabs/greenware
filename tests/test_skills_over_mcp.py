"""The skills over MCP's Skills extension, as a client that loads skills itself asks for them."""
import asyncio
import json
from hashlib import sha256

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fastmcp.skills import SkillsClientExtension

import greenware
from greenware.guide import list_skills, read_skill
from greenware.ops.mcp import server


def _asked(source, *, extension=True):
    """What the server gives: its skill entries, the bytes of each file they list, and its resources by address."""
    async def ask():
        async with Client(source, extensions=[SkillsClientExtension()] if extension else []) as client:
            resources = {str(r.uri): r for r in await client.list_resources()}
            entries = await client.list_skills() if extension else []
            read = {str(f.uri): (await client.read_resource(str(f.uri)))[0].text.encode("utf-8")
                    for entry in entries for f in entry.resources}
            return entries, read, resources

    return asyncio.run(ask())


@pytest.mark.parametrize("collection", [False, True])
def test_the_extension_lists_the_skills_this_server_offers_and_no_other(collection):
    entries, read, _ = _asked(server(collection=collection))
    offered = {info.name: info for info in list_skills(collection=collection, specialists=True)}
    assert {str(e.uri) for e in entries} == {f"skill://{name}/SKILL.md" for name in offered}
    assert ("greenware-remix-asset" in offered) == collection
    for entry in entries:
        name = entry.frontmatter.name
        info = offered[name]
        assert str(entry.uri) == f"skill://{name}/SKILL.md" and entry.frontmatter.description == info.description
        assert {str(f.uri) for f in entry.resources} == {f"skill://{name}/{rel}" for rel in info.files}
        for f in entry.resources:
            data = read[str(f.uri)]
            assert data == read_skill(name, str(f.uri).removeprefix(f"skill://{name}/")).encode("utf-8")
            assert f.size == len(data) and f.digest == f"sha256:{sha256(data).hexdigest()}"


def test_a_client_without_the_extension_reads_the_same_files_at_both_addresses():
    _, _, resources = _asked(server(), extension=False)

    async def read(uri):
        async with Client(server()) as client:
            return (await client.read_resource(uri))[0].text

    for info in list_skills(specialists=True):
        for rel in info.files:
            assert {f"greenware://skills/{info.name}/{rel}", f"skill://{info.name}/{rel}"} <= set(resources)
        assert asyncio.run(read(f"skill://{info.name}/SKILL.md")) == read_skill(info.name)


def test_the_server_a_new_workspace_starts_offers_its_skills(workspace):
    """Over stdio, from the settings `init` writes, as a client starts it."""
    greenware.init(path="studio", harness="claude-code")
    settings = json.loads((workspace / "studio" / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]["greenware"]
    entries, read, _ = _asked(StdioTransport(command=settings["command"], args=settings["args"],
                                             env=settings.get("env") or None))
    assert {e.frontmatter.name for e in entries} == {info.name for info in list_skills(specialists=True)}
    assert all(read.values())
