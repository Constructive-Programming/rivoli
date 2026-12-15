#!/usr/bin/env python3
"""**The Qwen4-MoE golden container, read by its layout spec alone** (stdlib only). The writer
(`qwen4_moe_anchor_golden`) checks every file it writes through THIS reader, which imports nothing
of the writer's, so a serializer bug cannot be read back through the same bug.

Layout: the sibling container `crates/oracles/src/golden.rs` reads (`GoldenSet::read_anchor_for`),
under the member magic. Little-endian, no alignment or padding, no trailing bytes:

    magic      8 bytes, b"RIVQ4GLD"
    n_meta     u64;  n_meta x (key, value), each a string: u64 byte length, then UTF-8
    n_float    u64;  n_float x tensor, element f32 LE
    n_int      u64;  n_int x tensor, element i64 LE
    tensor     name (string), rank u64, rank x dim u64, count u64, count x element

`SECTION_OF_DTYPE` is the spec's dtype rule: float32 goes to the float section; int64 and int32 go to
the int section, int32 widened (the container has no 32-bit integer section, so the record's own
dtype is pinned in the `records` metadata)."""

import collections
import math
import struct

MAGIC = b"RIVQ4GLD"
SECTIONS = (("float", 4), ("int", 8))
SECTION_OF_DTYPE = {"torch.float32": "float", "torch.int64": "int", "torch.int32": "int"}

Tensor = collections.namedtuple("Tensor", "section name shape raw")
Golden = collections.namedtuple("Golden", "meta tensors payload")


class LayoutError(AssertionError):
    """The bytes do not follow the layout."""


class _Cursor:
    def __init__(self, blob):
        self.blob, self.at = blob, 0

    def take(self, n, what):
        if self.at + n > len(self.blob):
            raise LayoutError(f"layout: truncated reading {what} at byte {self.at}: need {n}, "
                              f"{len(self.blob) - self.at} left")
        self.at += n
        return self.blob[self.at - n:self.at]

    def u64(self, what):
        return struct.unpack("<Q", self.take(8, what))[0]

    def text(self, what):
        raw = self.take(self.u64(f"{what} length"), what)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise LayoutError(f"layout: {what} ending at byte {self.at} is not UTF-8") from e


def _tensor(cur, section, width):
    name = cur.text(f"{section} tensor name")
    shape = [cur.u64(f"{name} dim") for _ in range(cur.u64(f"{name} rank"))]
    count = cur.u64(f"{name} count")
    if count != math.prod(shape):
        raise LayoutError(f"layout: {name} count {count} is not the product of its shape {shape}")
    return Tensor(section, name, shape, cur.take(count * width, f"{name} payload"))


def parse(blob):
    """`Golden(meta pairs in file order, tensors in file order, payload bytes after the meta)`."""
    cur = _Cursor(blob)
    magic = cur.take(8, "magic")
    if magic != MAGIC:
        raise LayoutError(f"magic {magic!r}, the member's is {MAGIC!r}")
    meta = [(cur.text("meta key"), cur.text("meta value")) for _ in range(cur.u64("meta count"))]
    start = cur.at
    tensors = [_tensor(cur, s, w) for s, w in SECTIONS for _ in range(cur.u64(f"{s} count"))]
    if cur.at != len(blob):
        raise LayoutError(f"layout: {len(blob) - cur.at} trailing bytes")
    return Golden(meta, tensors, blob[start:])
