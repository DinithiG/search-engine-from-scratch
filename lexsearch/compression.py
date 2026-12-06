"""Variable-byte (VByte) integer compression with delta (gap) encoding.

Postings lists store sorted document ids, so instead of [3, 7, 12, 40] we store the gaps
[3, 4, 5, 28]. Small numbers then fit in a single byte: each byte carries 7 bits of the
number, and the high bit marks the last byte of a number.

    300  ->  0b10_0101100  ->  bytes [0b0000_0010, 0b1010_1100]
                                        ^ more follows    ^ high bit set: last byte
"""

from __future__ import annotations


def encode(numbers: list[int], out: bytearray | None = None) -> bytearray:
    """Append the VByte encoding of non-negative integers to `out` (or a new buffer)."""
    buf = out if out is not None else bytearray()
    for n in numbers:
        if n < 0:
            raise ValueError(f"VByte encodes non-negative integers only, got {n}")
        chunk = []
        while True:
            chunk.append(n & 0x7F)
            n >>= 7
            if n == 0:
                break
        chunk[0] |= 0x80  # the least significant group is written last and marks the end
        buf.extend(reversed(chunk))
    return buf


def decode(data: bytes | memoryview, count: int, offset: int = 0) -> tuple[list[int], int]:
    """Read `count` integers starting at `offset`. Returns (numbers, new_offset)."""
    out = []
    n = 0
    i = offset
    while len(out) < count:
        b = data[i]
        i += 1
        if b & 0x80:
            out.append((n << 7) | (b & 0x7F))
            n = 0
        else:
            n = (n << 7) | b
    return out, i


def to_gaps(sorted_numbers: list[int]) -> list[int]:
    """[3, 7, 12] -> [3, 4, 5]"""
    prev = 0
    gaps = []
    for x in sorted_numbers:
        gaps.append(x - prev)
        prev = x
    return gaps


def from_gaps(gaps: list[int]) -> list[int]:
    """[3, 4, 5] -> [3, 7, 12]"""
    total = 0
    out = []
    for g in gaps:
        total += g
        out.append(total)
    return out
