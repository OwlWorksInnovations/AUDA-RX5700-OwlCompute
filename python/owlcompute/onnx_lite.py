"""Minimal ONNX reader (no ``onnx`` / protobuf dependency): nodes, attributes and weights.

Only what is needed to port a model by hand or to walk its graph: external data is
memory mapped, tensors come back as NumPy arrays.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List

import numpy as np

_DTYPES = {1: np.float32, 2: np.uint8, 3: np.int8, 5: np.int16, 6: np.int32, 7: np.int64,
           9: np.bool_, 10: np.float16, 11: np.float64, 12: np.uint32, 13: np.uint64}


def _fields(b: memoryview):
    i, n = 0, len(b)

    def varint(i):
        r = s = 0
        while True:
            c = b[i]
            i += 1
            r |= (c & 127) << s
            s += 7
            if c < 128:
                return r, i

    while i < n:
        key, i = varint(i)
        wire = key & 7
        if wire == 0:
            v, i = varint(i)
        elif wire == 2:
            ln, i = varint(i)
            v = b[i:i + ln]
            i += ln
        elif wire == 5:
            v = bytes(b[i:i + 4])
            i += 4
        elif wire == 1:
            v = bytes(b[i:i + 8])
            i += 8
        else:
            raise ValueError("unsupported wire type %d" % wire)
        yield key >> 3, wire, v


def _signed(v: int) -> int:
    return v - (1 << 64) if v >> 63 else v


def _ints(wire, v) -> List[int]:
    if wire == 0:
        return [_signed(v)]
    out, r, s = [], 0, 0
    for c in v:
        r |= (c & 127) << s
        s += 7
        if c < 128:
            out.append(_signed(r))
            r = s = 0
    return out


class Node:
    __slots__ = ("op", "name", "inputs", "outputs", "attrs", "domain")

    def __repr__(self):
        a = {k: (v if not isinstance(v, (np.ndarray, Graph)) else "<%s>" % type(v).__name__)
             for k, v in self.attrs.items()}
        return "%s(%s) -> %s %s" % (self.op, ", ".join(self.inputs), ", ".join(self.outputs), a)


class Graph:
    def __init__(self):
        self.nodes: List[Node] = []
        self.weights: Dict[str, np.ndarray] = {}
        self.inputs: List[str] = []
        self.outputs: List[str] = []


class _Reader:
    def __init__(self, path: Path):
        self.dir, self.maps = path.parent, {}

    def external(self, name, offset, length):
        if name not in self.maps:
            self.maps[name] = np.memmap(self.dir / name, np.uint8, "r")
        m = self.maps[name]
        return m[offset:offset + length if length is not None else None]

    def tensor(self, b):
        dims, dtype, name, raw, ext, loose = [], 1, "", None, {}, []
        for f, w, v in _fields(b):
            if f == 1:
                dims += _ints(w, v)
            elif f == 2:
                dtype = v
            elif f == 4:
                loose += list(np.frombuffer(v, "<f4"))
            elif f in (5, 7):
                loose += _ints(w, v)
            elif f == 8:
                name = bytes(v).decode()
            elif f == 9:
                raw = v
            elif f == 13:
                kv = {k: bytes(x).decode() for k, _, x in _fields(v)}
                ext[kv[1]] = kv.get(2, "")
        dt = _DTYPES[dtype]
        if ext:
            raw = self.external(ext["location"], int(ext.get("offset", 0)),
                                int(ext["length"]) if "length" in ext else None)
        if raw is not None:
            a = np.frombuffer(raw, dt)
        else:
            a = np.array(loose, dt)
        return name, a.reshape(dims)

    def attr(self, b):
        name, val, ints, floats = "", None, [], []
        for f, w, v in _fields(b):
            if f == 1:
                name = bytes(v).decode()
            elif f == 2:
                val = struct.unpack("<f", v)[0]
            elif f == 3:
                val = _signed(v)
            elif f == 4:
                val = bytes(v).decode("utf8", "replace")
            elif f == 5:
                val = self.tensor(v)[1]
            elif f == 6:
                val = self.graph(v)
            elif f == 7:
                floats += list(np.frombuffer(v, "<f4"))
            elif f == 8:
                ints += _ints(w, v)
        return name, val if val is not None else (ints or floats)

    def node(self, b):
        n = Node()
        n.op = n.name = n.domain = ""
        n.inputs, n.outputs, n.attrs = [], [], {}
        for f, _, v in _fields(b):
            if f == 1:
                n.inputs.append(bytes(v).decode())
            elif f == 2:
                n.outputs.append(bytes(v).decode())
            elif f == 3:
                n.name = bytes(v).decode()
            elif f == 4:
                n.op = bytes(v).decode()
            elif f == 5:
                k, a = self.attr(v)
                n.attrs[k] = a
            elif f == 7:
                n.domain = bytes(v).decode()
        return n

    def graph(self, b):
        g = Graph()
        for f, _, v in _fields(b):
            if f == 1:
                g.nodes.append(self.node(v))
            elif f == 5:
                k, a = self.tensor(v)
                g.weights[k] = a
            elif f in (11, 12):
                name = next(bytes(x).decode() for k, _, x in _fields(v) if k == 1)
                (g.inputs if f == 11 else g.outputs).append(name)
        return g


def load(path) -> Graph:
    path = Path(path)
    for f, _, v in _fields(memoryview(path.read_bytes())):
        if f == 7:
            return _Reader(path).graph(v)
    raise ValueError("no graph in %s" % path)
