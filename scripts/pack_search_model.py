"""Pack the word vectors behind the example search from the published model files, or check the packed copy.

Download model.safetensors and tokenizer.json of minishlab/blink-8M-int8 at the revision below into a folder, then:

    python scripts/pack_search_model.py <folder>
    python scripts/pack_search_model.py --check
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "src/greenware/examples/blink.zip"
MODEL = "minishlab/blink-8M-int8"
REVISION = "77b76fc18377f652b55eced0e361fe17f72ea71d"
VECTORS = "d2923fde5d7c143f486aa68ecd9d69fd5cd0b3f63b5362f660d7ac568158047a"
WORDS = "a621c510252c7b69f636d9bc54679c2d2521328b056aaa85266b7a8b638ce589"
SHAPE = (30000, 256)
NOTICE = f"""blink-8M-int8
https://huggingface.co/{MODEL}
Revision {REVISION}

By Stephan Tulkens and Thomas van Dongen (Minish). Published under the MIT License.
Greenware stores the same vectors and word list in a different container and changes no value.

MIT License

Copyright (c) 2024 Thomas van Dongen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def unpack(folder: Path) -> tuple[bytes, bytes]:
    """The int8 table and the word list, one word on each line in the table's order."""
    raw = (folder / "model.safetensors").read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    table = json.loads(raw[8:8 + size])["embeddings"]
    if table["dtype"] != "I8" or tuple(table["shape"]) != SHAPE:
        raise ValueError(f"Expected an int8 table of {SHAPE}, got {table}")
    start, end = table["data_offsets"]
    vocab = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    words = sorted(vocab, key=vocab.get)
    if [vocab[w] for w in words] != list(range(SHAPE[0])) or any("\n" in w for w in words):
        raise ValueError("The word list does not number the table's rows")
    return raw[8 + size + start:8 + size + end], "\n".join(words).encode()


def verify(packed: bytes) -> None:
    with ZipFile(BytesIO(packed)) as archive:
        if archive.namelist() != ["LICENSE.txt", "vectors.i8", "words.txt"]:
            raise ValueError("Unexpected files in blink.zip")
        found = sha256(archive.read("vectors.i8")).hexdigest(), sha256(archive.read("words.txt")).hexdigest()
        if found != (VECTORS, WORDS) or archive.read("LICENSE.txt").decode() != NOTICE:
            raise ValueError("blink.zip differs from the published model or its notice")


def main(argv: list[str]) -> None:
    if argv == ["--check"]:
        verify(ARCHIVE.read_bytes())
    elif len(argv) == 1:
        vectors, words = unpack(Path(argv[0]))
        result = BytesIO()
        with ZipFile(result, "w") as archive:
            for name, data in (("LICENSE.txt", NOTICE.encode()), ("vectors.i8", vectors), ("words.txt", words)):
                info = ZipInfo(name)
                info.create_system, info.external_attr = 3, 0o100644 << 16
                archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        verify(result.getvalue())
        ARCHIVE.write_bytes(result.getvalue())
    else:
        raise SystemExit(__doc__)
    print(f"blink.zip, {ARCHIVE.stat().st_size} bytes, {MODEL} at {REVISION[:12]}")


if __name__ == "__main__":
    main(sys.argv[1:])
