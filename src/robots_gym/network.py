"""The file of a trained network, as the robots' programs read it (`Network` in the Rust library).

A fully connected network: the count of layers, then for each layer its rows, columns, weights (one
row per output) and biases, as little-endian 32-bit numbers. A file may begin with a header, `RBNN`,
the version and the activation between the layers; one without is such a network with ELU.
"""

import struct
from pathlib import Path

import numpy as np

MAGIC = b"RBNN"
VERSION = 1
ELU = 0

Layers = list[tuple[np.ndarray, np.ndarray]]
"""Weights, one row per output, and biases of each layer."""


def load(file: bytes | str | Path) -> Layers:
    """The layers of a file or of its bytes, with or without a header."""
    data = file if isinstance(file, bytes) else Path(file).read_bytes()
    at = 0
    if data.startswith(MAGIC):
        version, activation = struct.unpack_from("<II", data, 4)
        if version != VERSION:
            raise ValueError(f"the file is of version {version}, this package reads {VERSION}")
        if activation != ELU:
            raise ValueError("its layers are joined by something other than ELU")
        at = 12
    (count,) = struct.unpack_from("<I", data, at)
    at += 4
    layers: Layers = []
    for _ in range(count):
        rows, columns = struct.unpack_from("<II", data, at)
        values = np.frombuffer(data, "<f4", rows * (columns + 1), at + 8)
        layers.append((values[: rows * columns].reshape(rows, columns), values[rows * columns :]))
        at += 8 + 4 * len(values)
    if at != len(data):
        raise ValueError(f"{len(data) - at} bytes too many")
    if not all(np.isfinite(part).all() for layer in layers for part in layer):
        raise ValueError("some of its numbers are not finite")
    return layers


def save(layers: Layers, header: bool = True) -> bytes:
    """The bytes of a file. Without `header` for programs that were built before there was one."""
    out = MAGIC + struct.pack("<II", VERSION, ELU) if header else b""
    out += struct.pack("<I", len(layers))
    for weights, biases in layers:
        out += struct.pack("<II", *weights.shape)
        out += weights.astype("<f4").tobytes() + biases.astype("<f4").tobytes()
    return out
