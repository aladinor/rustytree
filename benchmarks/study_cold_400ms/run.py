"""Alternate variants across fresh processes; write raw JSON lines and medians.

usage: run.py PY ROUNDS PAUSE OUTFILE [variant=flags ...] [--read] [--snap ID]
"""
import json, os, re, subprocess, sys, statistics as st
py, rounds, pause, outfile = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
rest = sys.argv[5:]
read = "--read" in rest
snap = ""
if "--snap" in rest:
    snap = rest[rest.index("--snap") + 1]
variants = {}
for a in rest:
    if "=" in a and not a.startswith("--"):
        k, v = a.split("=", 1); variants[k] = v
if not variants:
    P = "group,skipidx,fetch,async,warm,gc"
    variants = {"main": "", "proto-public": P, "proto-private": P + ",direct"}
here = os.path.dirname(os.path.abspath(__file__))
rows = {m: [] for m in variants}
with open(outfile, "a") as fh:
    for i in range(rounds):
        for m, flags in variants.items():
            env = {**os.environ, "RUSTYTREE_TIMING": "1", "RT_MARKS": "1", "RT_PROTO": flags}
            env.pop("VIRTUAL_ENV", None)
            args = [py, os.path.join(here, "child.py"), json.dumps({"lazy_indexes": True}), pause, snap]
            if read: args.append("--read")
            p = subprocess.run(args, capture_output=True, text=True, env=env, timeout=300)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            if not line:
                print("FAILED", m, p.stderr[-2000:]); continue
            r = json.loads(line[7:])
            spans = re.findall(r"\[rustytree timing\] ([^:]+): ([0-9.]+)s", p.stderr)
            sp = {}
            for k, v in spans:
                k = re.sub(r" \(.*\)", "", k)
                sp.setdefault(k, float(v))
            marks = {k: float(v) for k, v in re.findall(r"\[rustytree mark\] ([^:]+): ([0-9.]+)", p.stderr)}
            if "call" in marks:
                r["marks"] = {k: round(v - marks["call"], 4) for k, v in marks.items()}
            r.update(variant=m, flags=flags, round=i, pause=float(pause), spans=sp)
            walk = sp.get("walk", 0.0)
            if "wait" in sp:
                r["python"] = r["first"] - sp["wait"] - sp.get("marshal", 0)
            else:
                r["python"] = r["first"] - walk - sp.get("session build", 0) - sp.get("eager phase", 0) - sp.get("marshal", 0)
            r["fetch"] = sp.get("parallel snapshot fetch")
            r["walk"] = walk
            rows[m].append(r)
            fh.write(json.dumps(r) + "\n"); fh.flush()
            f = r["fetch"]
            print(f"r{i} {m:14s} open {r['first']:.3f}  walk {walk:.3f}  fetch {f if f is None else round(f,3)}  "
                  f"wait {sp.get('wait', float('nan')):.3f}  python {r['python']:.3f}"
                  + (f"  read {r['read']:.3f}" if read else "") + f"  marks {r.get('marks')}", flush=True)
for m, rs in rows.items():
    if not rs: continue
    xs = [r["first"] for r in rs]
    def med(k):
        v = [r[k] for r in rs if r.get(k) is not None]
        return round(st.median(v), 3) if v else None
    print(f"SUMMARY {m:14s} n={len(xs)} median {st.median(xs):.3f} min {min(xs):.3f} max {max(xs):.3f} "
          f"walk {med('walk')} fetch {med('fetch')} python {med('python')}"
          + (f" read {med('read')}" if read else ""))
