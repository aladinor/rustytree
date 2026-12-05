"""Per-connection timeline from a RUSTYTREE_LOG=hyper_util=trace log.

usage: conntl.py LOG

Times are seconds after the first `Http::connect` (the open's first connection
attempt), from the tracing timestamps. For each connection: TCP connect
started, TCP connected, HTTP/1 handshake done (TLS done), and the
`[fetch part]` lines' header/done times for reference.
"""
import re
import sys
from datetime import datetime

rows = []
for line in open(sys.argv[1]):
    m = re.match(r"(\d{4}-\d\d-\d\dT[\d:.]+)Z\s+\w+\s+(.*)", line)
    if not m:
        continue
    t = datetime.fromisoformat(m.group(1)).timestamp()
    rows.append((t, m.group(2)))
t0 = next(t for t, msg in rows if "Http::connect" in msg)
ev = {"Http::connect": [], "connecting to": [], "connected to": [], "http1 handshake complete": []}
for t, msg in rows:
    for k in ev:
        if k in msg:
            ev[k].append(round((t - t0) * 1000, 1))
for k, v in ev.items():
    v.sort()
    if v:
        print(f"{k:28s} n={len(v):2d} first {v[0]:7.1f} ms  median {v[len(v)//2]:7.1f}  last {v[-1]:7.1f}")
