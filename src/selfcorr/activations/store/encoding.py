"""Lossless native tensor encoding (M5-D3; D-148, D-222).

Logical representation (authoritative): the native bits of the observed tensor dtype, rows of ``hidden_size``
elements in ascending logical position, row-major, **little-endian** byte order regardless of the host. The logical
SHA-256 is computed over exactly these bytes (it equals the M4 per-vector ``tensor_sha256`` of each row on a
little-endian host, which is every host this repository supports; a big-endian host is byte-swapped explicitly).

Physical representation: the logical bytes after an optional lossless codec. The container dtype is metadata only
(``StoredEncoding``): ``conversion='none'`` stores the logical dtype, ``'bit_reinterpretation'`` labels the same bits as
an integer container of equal width (e.g. bfloat16 as uint16) - the bytes are identical, so a bit-reinterpreted
encoding can never change a value. ``numeric_cast`` (and with it every lossy quantization or dtype conversion) is
refused for original activations. Supported codecs are the losslessly reversible stdlib codecs ``zlib:<1-9>``,
``lzma:<0-9>`` and ``shuffle-zlib:<1-9>`` (byte-plane shuffle, then zlib); every decode is checked against the logical
length and checksum by the reader. No production codec is selected (D-041 stays OPEN).
"""

from __future__ import annotations

import hashlib
import lzma
import re
import sys
import zlib
from typing import Optional

from ...contracts.capture import StoredEncoding
from ...errors import SchemaError

ELEMENT_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}
_CODEC = re.compile(r"^(?P<name>zlib|lzma|shuffle-zlib):(?P<level>\d)$")


class UnsupportedEncoding(SchemaError):
    """An encoding that cannot losslessly preserve native bits (refused, never silently converted)."""


def torch_dtype(logical_dtype: str):
    import torch

    try:
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[logical_dtype]
    except KeyError:
        raise UnsupportedEncoding(f"unsupported logical dtype {logical_dtype!r}") from None


def check_codec(codec: Optional[str]) -> None:
    if codec is None:
        return
    m = _CODEC.match(codec)
    if m is None:
        raise UnsupportedEncoding(f"unsupported codec {codec!r} (lossless: zlib:<1-9>, lzma:<0-9>, "
                                  "shuffle-zlib:<1-9>, or none)")
    level = int(m.group("level"))
    if m.group("name") in ("zlib", "shuffle-zlib") and level == 0:
        raise UnsupportedEncoding("zlib level 0 is not a compression codec; use no codec")


def native_encoding(logical_dtype: str, *, container: str = "native", codec: Optional[str] = None) -> StoredEncoding:
    """The supported lossless encodings. ``container='native'`` stores the logical dtype; ``'bits'`` labels the same
    bytes with the unsigned integer container of the same width."""
    if logical_dtype not in ELEMENT_BYTES:
        raise UnsupportedEncoding(f"unsupported logical dtype {logical_dtype!r}")
    check_codec(codec)
    if container == "native":
        enc = StoredEncoding(logical_dtype=logical_dtype, container_dtype=logical_dtype, conversion="none",
                             compression=codec)
    elif container == "bits":
        enc = StoredEncoding(logical_dtype=logical_dtype, conversion="bit_reinterpretation", compression=codec,
                             container_dtype="uint16" if ELEMENT_BYTES[logical_dtype] == 2 else "uint32")
    else:
        raise UnsupportedEncoding(f"unknown container mode {container!r}")
    check_encoding(enc)
    return enc


def check_encoding(enc: StoredEncoding) -> None:
    """Refuse anything that is not exact native-bit preservation (M5-D3)."""
    if not enc.preserves_native_bits:
        raise UnsupportedEncoding(f"{enc.conversion} {enc.logical_dtype}->{enc.container_dtype} is a value "
                                  "conversion; original activations are stored only as their native bits")
    if enc.logical_dtype not in ELEMENT_BYTES:
        raise UnsupportedEncoding(f"unsupported logical dtype {enc.logical_dtype!r}")
    check_codec(enc.compression)


def tensor_to_bytes(t, logical_dtype: str) -> bytes:
    """Native little-endian bytes of a CPU tensor whose dtype IS the logical dtype (never converted)."""
    import torch

    if t.dtype != torch_dtype(logical_dtype):
        raise UnsupportedEncoding(f"tensor dtype {t.dtype} is not the logical dtype {logical_dtype} (no conversion)")
    if t.device.type != "cpu":
        raise UnsupportedEncoding("only CPU tensors are serialized (device transfer is a separate, verified step)")
    raw = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    if sys.byteorder != "little":                 # pragma: no cover - no big-endian host in this environment
        raw = _byteswap(raw, ELEMENT_BYTES[logical_dtype])
    return raw


def bytes_to_tensor(data: bytes, logical_dtype: str, shape: tuple[int, ...]):
    """Rebuild a tensor of the logical dtype from its native little-endian bytes (bit-exact, no conversion)."""
    import torch

    width = ELEMENT_BYTES[logical_dtype]
    n = 1
    for s in shape:
        n *= int(s)
    if len(data) != n * width:
        raise SchemaError(f"{len(data)} logical bytes do not hold {tuple(shape)} {logical_dtype} elements")
    if sys.byteorder != "little":                 # pragma: no cover
        data = _byteswap(data, width)
    buf = torch.frombuffer(bytearray(data), dtype=torch.uint8) if data else torch.empty(0, dtype=torch.uint8)
    return buf.view(torch_dtype(logical_dtype)).reshape(tuple(int(s) for s in shape)).clone()


def _byteswap(data: bytes, width: int) -> bytes:
    import numpy as np

    return np.frombuffer(data, dtype=np.uint8).reshape(-1, width)[:, ::-1].tobytes()


def encode(logical: bytes, enc: StoredEncoding) -> bytes:
    check_encoding(enc)
    codec = enc.compression
    if codec is None:
        return logical
    name, level = codec.split(":")
    if name == "zlib":
        return zlib.compress(logical, int(level))
    if name == "lzma":
        return lzma.compress(logical, preset=int(level))
    return zlib.compress(_shuffle(logical, ELEMENT_BYTES[enc.logical_dtype]), int(level))


def encoded_size_bound(logical_nbytes: int, codec: Optional[str]) -> int:
    """The most bytes :func:`encode` may produce for ONE block of ``logical_nbytes`` native bytes, whatever its content
    (M8.1, D-350). Incompressible data grows, so the logical size is never this bound for a real codec.

    * no codec: the logical bytes themselves;
    * ``zlib`` and ``shuffle-zlib`` (the shuffle is a permutation): the documented ``compressBound`` of zlib for the
      default window and memory level; a zlib-ng build may add up to one bit per byte, so its larger bound is used
      when the interpreter reports one;
    * ``lzma``: an xz stream with one block. LZMA2 stores a chunk uncompressed when it would grow, at a few header
      bytes per chunk of at most 64 KiB; half-size chunks and 256 bytes for stream, block, index and check are assumed.
    """
    check_codec(codec)
    n = logical_nbytes
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise UnsupportedEncoding(f"a logical block size is a non-negative integer, not {n!r}")
    if codec is None:
        return n
    if codec.startswith("lzma:"):
        return n + 6 * (n // (32 << 10) + 1) + 256
    if hasattr(zlib, "ZLIBNG_VERSION"):              # pragma: no cover - depends on the interpreter build
        return n + (n + 7) // 8 + 64
    return n + (n >> 12) + (n >> 14) + (n >> 25) + 13


def decode(physical: bytes, enc: StoredEncoding, logical_nbytes: int) -> bytes:
    check_encoding(enc)
    codec = enc.compression
    if codec is None:
        out = physical
    else:
        name, _ = codec.split(":")
        try:
            if name == "zlib":
                out = zlib.decompress(physical)
            elif name == "lzma":
                out = lzma.decompress(physical)
            else:
                out = _unshuffle(zlib.decompress(physical), ELEMENT_BYTES[enc.logical_dtype])
        except (zlib.error, lzma.LZMAError) as exc:
            raise SchemaError(f"corrupted encoded block ({type(exc).__name__}: {exc})") from None
    if len(out) != logical_nbytes:
        raise SchemaError(f"decoded {len(out)} bytes, expected {logical_nbytes} (truncated or corrupted block)")
    return out


def _shuffle(data: bytes, width: int) -> bytes:
    import numpy as np

    return np.frombuffer(data, dtype=np.uint8).reshape(-1, width).T.copy().tobytes()


def _unshuffle(data: bytes, width: int) -> bytes:
    import numpy as np

    return np.frombuffer(data, dtype=np.uint8).reshape(width, -1).T.copy().tobytes()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bits_equal(a, b) -> bool:
    """Bitwise tensor equality (NaN payloads, signed zeros and infinities included)."""
    import torch

    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))
