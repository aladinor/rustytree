"""Per-variant medians, min, max of the open, its split, the read and the
end-to-end time (Repository.open + readonly_session + open, outside the
protocol) from a run2.py JSONL file. usage: stats.py FILE"""
import json, sys, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1])]
by = {}
for r in rows:
    by.setdefault(r["variant"], []).append(r)
def mmm(xs):
    xs = [x for x in xs if x is not None]
    return f"{st.median(xs):.3f} ({min(xs):.3f}-{max(xs):.3f})" if xs else "-"
for v, rs in by.items():
    d = lambda k: [r["dbg"].get(k) for r in rs]
    print(f"{v:16s} n={len(rs)} open {mmm([r['first'] for r in rs])} | ttfb {mmm(d('first_headers'))} prefix {mmm(d('prefix_ready'))} "
          f"walk-ret {mmm(d('handed'))} python {mmm([r['python'] for r in rs])} full-in {mmm(d('full_in'))} | "
          f"read {mmm([r.get('read') for r in rs])} | e2e {mmm([r['repo_open'] + r['session'] + r['first'] for r in rs])} "
          f"repo {mmm([r['repo_open'] for r in rs])} sess {mmm([r['session'] for r in rs])} | snapshots {len({r['snapshot'] for r in rs})} hedges {sum(r['dbg']['hedges'] for r in rs)}")
