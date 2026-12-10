"""Requests made during the first read after the open, from a hyper_util trace.

usage: readtrace.py LOG  (the child prints '[rustytree mark] read-start/read-end')
"""
import re, sys
from datetime import datetime
rows = []
for line in open(sys.argv[1]):
    m = re.match(r"(\d{4}-\d\d-\d\dT[\d:.]+)Z\s+(\w+)\s+(.*)", line)
    if m:
        rows.append((datetime.fromisoformat(m.group(1)).timestamp(), m.group(3)))
    elif "READ-START" in line or "READ-END" in line:
        rows.append((None, line.strip()))
# Times relative to READ-START: the line printed right before the read; take the next timestamped row.
start = None
for i, (t, msg) in enumerate(rows):
    if t is None and "READ-START" in msg:
        start = next(tt for tt, _ in rows[i + 1:] if tt is not None)
        idx = i
        break
if start is None:
    sys.exit("no READ-START")
for t, msg in rows[idx:]:
    if t is None:
        print(msg); continue
    if any(k in msg for k in ("connecting to", "connected to", "handshake complete", "reuse idle", "checkout waiting", "pooling idle", "Http::connect")):
        print(f"{(t - start) * 1000:8.1f} ms  {re.sub(r'try_op:try_attempt{attempt=1}: ', '', msg)[:120]}")
