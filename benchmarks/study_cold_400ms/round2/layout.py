"""Where the node part of an icechunk snapshot file ends (decoded and compressed).

usage: layout.py SNAPSHOT_FILE

Walks the flatbuffer by hand (schema: icechunk-format 2.4.1 snapshot.fbs) and
records every byte the root table, the `nodes` vector and every node reach
(vtables included). Then streams the zstd frame in 4 KB steps to find how many
compressed bytes decode that far.
"""
import struct
import sys

import zstandard

HEADER = 39
raw = open(sys.argv[1], "rb").read()
frame = raw[HEADER:]
buf = zstandard.ZstdDecompressor().decompress(frame)
print("file", len(raw), "decoded", len(buf), "header", raw[:12], raw[12:36].strip(), list(raw[36:39]))

hi = 0          # one past the highest byte touched
lo_tail = None  # lowest byte of what is touched only through non-node fields


def touch(a, n):
    global hi
    hi = max(hi, a + n)


def u32(a):
    touch(a, 4)
    return struct.unpack_from("<I", buf, a)[0]


def i32(a):
    touch(a, 4)
    return struct.unpack_from("<i", buf, a)[0]


def u16(a):
    touch(a, 2)
    return struct.unpack_from("<H", buf, a)[0]


def table(pos):
    vt = pos - i32(pos)
    vlen = u16(vt)
    tlen = u16(vt + 2)
    touch(vt, vlen)
    touch(pos, tlen)
    nf = (vlen - 4) // 2
    return [u16(vt + 4 + 2 * i) for i in range(nf)]


def field(pos, fields, i):
    return pos + fields[i] if i < len(fields) and fields[i] else None


def deref(a):
    return a + u32(a)


def vector(a, elem):
    n = u32(a)
    touch(a + 4, n * elem)
    return n, a + 4


def string(a):
    n = u32(a)
    touch(a + 4, n + 1)


def node(pos):
    f = table(pos)
    string(deref(field(pos, f, 1)))
    vector(deref(field(pos, f, 2)), 1)
    t = field(pos, f, 3)
    kind = buf[t] if t else 0
    p = field(pos, f, 4)
    if p:
        d = deref(p)
        df = table(d)
        if kind == 1:  # Array
            for i, elem in ((0, 16),):
                a = field(d, df, i)
                if a:
                    vector(deref(a), elem)
            a = field(d, df, 1)
            if a:
                n, s = vector(deref(a), 4)
                for k in range(n):
                    t2 = deref(s + 4 * k)
                    f2 = table(t2)
                    a2 = field(t2, f2, 0)
                    if a2:
                        string(deref(a2))
            a = field(d, df, 2)
            n, s = vector(deref(a), 4)
            for k in range(n):
                t2 = deref(s + 4 * k)
                f2 = table(t2)
                vector(deref(field(t2, f2, 1)), 8)
            a = field(d, df, 3)
            if a:
                n, s = vector(deref(a), 4)
                for k in range(n):
                    table(deref(s + 4 * k))
    e = field(pos, f, 5)
    if e:
        vector(deref(e), 1)


root = u32(0)
print("identifier", buf[4:8])
rf = table(root)
nodes_at = deref(field(root, rf, 2))
n, start = vector(nodes_at, 4)
lows = []
for k in range(n):
    node(deref(start + 4 * k))
print("nodes", n, "node part ends at decoded byte", hi, f"({hi / len(buf):.1%})")
# What the other root fields point at (where the tail starts).
for name, i in (("message", 4), ("metadata", 5), ("manifest_files", 6), ("manifest_files_v2", 7)):
    a = field(root, rf, i)
    if a:
        print(f"  {name} at {deref(a)}")

# Compressed bytes needed to decode `hi` bytes.
d = zstandard.ZstdDecompressor().decompressobj()
out = 0
step = 4096
for off in range(0, len(frame), step):
    out += len(d.decompress(frame[off:off + step]))
    if out >= hi:
        need = HEADER + off + step
        print("compressed bytes needed (4 KB steps)", need, f"({need / len(raw):.1%})")
        break
