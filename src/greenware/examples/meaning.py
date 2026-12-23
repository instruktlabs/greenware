"""Order the examples by how close their words are in meaning to a search.

blink.zip holds one row of 256 numbers for each of 30,000 words and word pieces, from minishlab/blink-8M-int8 (MIT).
A text is the average of its rows. Two texts are close when the averages point the same way. It runs on NumPy, reads
nothing from the network and gives the same order every time.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from io import BytesIO
import re
import unicodedata
import zlib
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np

# These say how finished an example is, not what it shows.
PURPOSES = {"showcase", "technique", "component", "asset", "scene", "starter"}


@lru_cache(maxsize=1)
def _table() -> tuple[np.ndarray, dict[str, int]] | None:
    """The rows and the row of each word, or None when the file is missing or damaged."""
    try:
        with ZipFile(BytesIO(files(__package__).joinpath("blink.zip").read_bytes())) as archive:
            vectors = np.frombuffer(archive.read("vectors.i8"), np.int8).reshape(30000, 256)
            words = archive.read("words.txt").decode("utf-8").split("\n")
    except (BadZipFile, KeyError, OSError, ValueError, zlib.error):
        return None
    return (vectors, {word: row for row, word in enumerate(words)}) if len(words) == len(vectors) else None


def pieces(text: str, words: dict[str, int]) -> list[int]:
    """The rows of a text's words. A word that is not listed is split into the longest pieces that are."""
    plain = "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")
    rows: list[int] = []
    for word in re.findall(r"[^\W_]+|[^\w\s]|_", plain):
        start, found = 0, []
        while start < len(word):
            for end in range(len(word), start, -1):
                row = words.get(("##" if start else "") + word[start:end])
                if row is not None:
                    found.append(row)
                    start = end
                    break
            else:
                found = []
                break
        rows += found
    return rows


def _direction(text: str, table) -> np.ndarray:
    vectors, words = table
    rows = pieces(text, words)
    mean = vectors[rows].astype(np.float32).mean(axis=0) if rows else np.zeros(vectors.shape[1], np.float32)
    return mean / max(float(np.linalg.norm(mean)), 1e-9)


@lru_cache(maxsize=512)
def _example(title: str, tags: tuple[str, ...], description: str) -> tuple[np.ndarray, np.ndarray]:
    """One direction for the whole entry, and one each for its title, its description and every tag."""
    table = _table()
    whole = _direction(f"{title}. {', '.join(tags)}. {description}", table)
    return whole, np.array([_direction(t, table) for t in (title, description, *tags)])


def scores(query: str, rows: list[dict[str, Any]], like: dict[str, Any] | None = None) -> list[float] | None:
    """How close each example is to the search, from -1 to 1. None when there is nothing to compare with.

    Half comes from the entry as a whole and half from its closest title, description or tag, so a short search still
    finds an example that says a lot of other things. With `like`, an example that already answers the search, most of
    the score is how close each one is to that example: after a motorcycle come cars, not other things with wheels.
    """
    table = _table()
    if table is None:
        return None
    asked = _direction(query, table)
    if not asked.any():
        return None
    def entry(row):
        return _example(row["title"], tuple(t for t in row["tags"] if t not in PURPOSES), row["description"])

    result = []
    for row in rows:
        whole, parts = entry(row)
        score = .5 * (whole @ asked) + .5 * (parts @ asked).max()
        result.append(float(score if like is None else .3 * score + .7 * (whole @ entry(like)[0])))
    return result
