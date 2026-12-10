import json, os, re, subprocess, sys, statistics as st
py, rounds = sys.argv[1], int(sys.argv[2])
variants = {"main": "", "plan+skipidx (public API)": "group,skipidx", "plan+skipidx+direct": "group,direct,skipidx"}
rows = {m: [] for m in variants}
for i in range(rounds):
    for m, flags in variants.items():
        env = {**os.environ, "RUSTYTREE_TIMING": "1", "RT_PROTO": flags}; env.pop("VIRTUAL_ENV", None)
        p = subprocess.run([py, os.path.join(os.path.dirname(__file__), "child.py"), json.dumps({"lazy_indexes": True})], capture_output=True, text=True, env=env, timeout=300)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if not line: print(p.stderr[-1500:]); continue
        r = json.loads(line[7:])
        spans = re.findall(r"\[rustytree timing\] ([^:]+): ([0-9.]+)s", p.stderr)
        first = {k: float(v) for k, v in spans[:4]}
        r["walk"] = first.get("walk (metadata)"); r["py_first"] = r["first"] - sum(first.values())
        rows[m].append(r)
        print(f"{m:28s} first {r['first']:.3f} (walk {r['walk']:.3f}, python {r['py_first']:.3f})  repeat {r['repeat']:.3f}", flush=True)
for m, rs in rows.items():
    if rs:
        print("MEDIAN", f"{m:28s}", {k: round(st.median(r[k] for r in rs), 3) for k in ("first", "walk", "py_first", "repeat")})
