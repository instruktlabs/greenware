"""`discover` and `source` say how long their answers can be, so a client that files long answers passes them on."""
from __future__ import annotations

import asyncio
import json

from greenware.guide import catalog
from greenware.record.limits import LIMITS

SIZE = "anthropic/maxResultSizeChars"
CEILING = 500_000  # Claude Code takes no larger size than this


def _asked(call=None):
    """Each tool's declared size, or the text of one call."""
    from fastmcp import Client

    from greenware.ops.mcp import server

    async def go():
        async with Client(server(everything=True)) as client:
            if call is None:
                return {t.name: (t.model_dump(by_alias=True).get("_meta") or {}).get(SIZE)
                        for t in await client.list_tools()}
            return "".join(part.text for part in (await client.call_tool(*call)).content if part.type == "text")

    return asyncio.run(go())


def test_only_the_two_long_answers_declare_a_size():
    declared = {name: size for name, size in _asked().items() if size is not None}
    assert set(declared) == {"discover", "source"}
    assert catalog.MAX_DETAIL_CHARS < declared["discover"] <= CEILING
    assert LIMITS["source_chars"] < declared["source"] <= CEILING


def test_the_longest_program_fits_the_declared_size(tmp_path, monkeypatch):
    """Nearly every character of it is a quote, which JSON writes as two."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "programs").mkdir()
    head = 'from greenware import Asset, box\n\n\ndef build(p):\n    a = Asset("quotes")\n' \
           '    a.part(box(1, 1, 1))\n    return a\n'
    row = "# " + '"' * 117 + "\n"
    text = head + row * ((LIMITS["source_chars"] - len(head)) // len(row))
    (tmp_path / "programs" / "quotes.gw.py").write_text(text, encoding="utf-8", newline="\n")
    answer = _asked(("source", {"program": "programs/quotes.gw.py"}))
    assert not json.loads(answer)["truncated"]
    assert 1.9 * len(text) < len(answer) <= _asked()["source"]


def test_twenty_large_entries_fit_the_declared_size():
    largest = [e["id"] for e in sorted(catalog.all_entries(), key=lambda e: -len(str(e)))][:catalog.MAX_DETAIL_IDS]
    assert len(_asked(("discover", {"ids": largest}))) <= _asked()["discover"]
