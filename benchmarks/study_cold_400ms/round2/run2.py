"""Alternate variants across fresh processes; write raw JSON lines and medians.

usage: run2.py PY ROUNDS PAUSE OUTFILE [name=flags[;ENV=VAL...] ...] [--read] [--snap ID]

Each variant is `name=RT_PROTO flags`, optionally followed by `;VAR=value`
pairs for extra environment (e.g. RT_FETCH_PARTS=16). Every run gets
RUSTYTREE_TIMING, RT_PROTO_TIMING, RT_MARKS and RT_FETCH_DEBUG.
"""
import json, os, re, subprocess, sys, statistics as st
py, rounds, pause, outfile = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
rest = sys.argv[5:]
read = "--read" in rest
snap = rest[rest.index("--snap") + 1] if "--snap" in rest else ""
variants = {}
for a in rest:
    if "=" in a and not a.startswith("--"):
        k, v = a.split("=", 1)
        parts = v.split(";")
        extra = dict(p.split("=", 1) for p in parts[1:])
        variants[k] = (parts[0], extra)
here = os.path.dirname(os.path.abspath(__file__))
rows = {m: [] for m in variants}


def fnum(pat, text, how=min):
    xs = [float(x) for x in re.findall(pat, text)]
    return round(how(xs), 4) if xs else None


with open(outfile, "a") as fh:
    for i in range(rounds):
        for m, (flags, extra) in variants.items():
            extra = dict(extra)
            vpause = extra.pop("PAUSE", pause)
            env = {**os.environ, "RUSTYTREE_TIMING": "1", "RT_PROTO_TIMING": "1", "RT_MARKS": "1",
                   "RT_FETCH_DEBUG": "1", "RT_PROTO": flags, **extra}
            env.pop("VIRTUAL_ENV", None)
            args = [py, os.path.join(here, "child2.py"), json.dumps({"lazy_indexes": True}), vpause, snap]
            if read:
                args.append("--read")
            p = subprocess.run(args, capture_output=True, text=True, env=env, timeout=300)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            if not line:
                print("FAILED", m, p.stderr[-3000:], flush=True)
                continue
            r = json.loads(line[7:])
            err = p.stderr
            spans = {}
            for k, v in re.findall(r"\[rustytree timing\] ([^:]+): ([0-9.]+)s", err):
                spans.setdefault(re.sub(r" \(.*\)", "", k), float(v))
            marks = {k: float(v) for k, v in re.findall(r"\[rustytree mark\] ([^:]+): ([0-9.]+)", err)}
            if "call" in marks:
                r["marks"] = {k: round(v - marks["call"], 4) for k, v in marks.items()}
            # Debug times are relative to start_open_datatree (~ the 'started' mark).
            base = r.get("marks", {}).get("started", 0.0) - 0.0003 if "started" in r.get("marks", {}) else None
            dbg = {
                "first_headers": fnum(r"\[fetch [0-9.]+\] head part .* headers ([0-9.]+)", err),
                "head_done": fnum(r"\[fetch [0-9.]+\] head part .* done ([0-9.]+)", err, max),
                "prefix_ready": fnum(r"\[fetch ([0-9.]+)\] prefix ready", err),
                "full_in": fnum(r"\[fetch ([0-9.]+)\] full object in", err),
                "handed": fnum(r"\[fetch ([0-9.]+)\] walk result handed", err),
                "cached": fnum(r"\[fetch ([0-9.]+)\] session snapshot in cache", err),
                "hedges": len(re.findall(r"hedge won", err)),
            }
            r["dbg"] = dbg
            r["verify"] = re.findall(r"\[fast snapshot verify\] (.*)", err)
            r.update(variant=m, flags=flags, extra=extra, round=i, pause=float(vpause), spans=spans)
            wait = spans.get("wait")
            r["python"] = r["first"] - wait - spans.get("marshal", 0) if wait is not None else (
                r["first"] - spans.get("walk", 0) - spans.get("session build", 0) - spans.get("eager phase", 0) - spans.get("marshal", 0))
            rows[m].append(r)
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"r{i} {m:16s} open {r['first']:.3f} python {r['python']:.3f} "
                  + (f"read {r['read']:.3f} " if read else "")
                  + f"ttfb {dbg['first_headers']} prefix {dbg['prefix_ready']} handed {dbg['handed']} full {dbg['full_in']} cached {dbg['cached']} hedges {dbg['hedges']} "
                  + f"e2e {r['repo_open'] + r['session'] + r['first']:.3f}" + (f" VERIFY {r['verify']}" if r['verify'] else ""), flush=True)
for m, rs in rows.items():
    if not rs:
        continue
    xs = [r["first"] for r in rs]
    def med(f):
        v = [f(r) for r in rs]
        v = [x for x in v if x is not None]
        return round(st.median(v), 3) if v else None
    print(f"SUMMARY {m:16s} n={len(xs)} median {st.median(xs):.3f} min {min(xs):.3f} max {max(xs):.3f} "
          f"python {med(lambda r: r['python'])} ttfb {med(lambda r: r['dbg']['first_headers'])} "
          f"prefix {med(lambda r: r['dbg']['prefix_ready'])} handed {med(lambda r: r['dbg']['handed'])} "
          f"full {med(lambda r: r['dbg']['full_in'])} cached {med(lambda r: r['dbg']['cached'])}"
          + (f" read {med(lambda r: r.get('read'))} (min {min(r['read'] for r in rs):.3f} max {max(r['read'] for r in rs):.3f})" if read else "")
          + f" e2e {med(lambda r: r['repo_open'] + r['session'] + r['first'])}")
