"""Binary chunk padding stays outside image payloads and declared lengths."""

import hashlib
import struct

import pytest

from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import pack_glb


@pytest.mark.parametrize("payload", [b"a", b"ab", b"abc", b"abcd"])
def test_pad_only_the_bin_chunk(payload):
    size = len(payload)
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": size}],
           "bufferViews": [{"buffer": 0, "byteLength": size}]}
    data = pack_glb(doc, payload)
    assert len(data) % 4 == 0
    (json_length,) = struct.unpack_from("<I", data, 12)
    assert json_length % 4 == 0
    assert struct.unpack_from("<I4s", data, 20 + json_length) == (4, b"BIN\0")
    info, raw = parse_glb(data)
    assert info == doc
    assert info["buffers"][0]["byteLength"] == info["bufferViews"][0]["byteLength"] == size
    assert raw == payload + bytes(4 - size)
    assert pack_glb(info, raw) == data


def test_already_aligned_bytes_unchanged():
    # Digest from the pre-padding encoder, including the original JSON and BIN headers.
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": 4}]}
    data = pack_glb(doc, b"abcd")
    assert hashlib.sha256(data).hexdigest() == "872e96d47d9a08291b4fbd8ff2ab792423539d8f13331be4ab06e13719c1bdd0"


def test_padding_does_not_modify_the_input_stream():
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": 3}]}
    raw = bytearray(b"abc")
    data = pack_glb(doc, raw)
    assert raw == b"abc"
    assert data.endswith(b"abc\0")
