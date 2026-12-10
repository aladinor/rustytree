import json, os, re, subprocess, sys, statistics as st
py, rounds = sys.argv[1], int(sys.argv[2])
modes = {"lazy": {"lazy_indexes": True}, "lazy+nodefidx": {"lazy_indexes": True, "create_default_indexes": False}}
rows = {m: [] for m in modes}
for i in range(rounds):
    for m, kw in modes.items():
        env = {**os.environ, "RUSTYTREE_TIMING": "1"}; env.pop("VIRTUAL_ENV", None)
        p = subprocess.run([py, os.path.join(os.path.dirname(__file__), "child.py"), json.dumps(kw)], capture_output=True, text=True, env=env, timeout=300)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if not line: print(p.stderr[-1500:]); continue
        r = json.loads(line[7:])
        spans = re.findall(r"\[rustytree timing\] ([^:]+): ([0-9.]+)s", p.stderr)
        first = {}
        for k, v in spans[:4]: first[k] = float(v)
        r["walk"] = first.get("walk (metadata)"); r["marshal"] = first.get("marshal")
        r["py_first"] = r["first"] - sum(first.values())
        rows[m].append(r)
        print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
for m, rs in rows.items():
    if rs:
        print("MEDIAN", m, {k: round(st.median(r[k] for r in rs), 3) for k in rs[0] if isinstance(rs[0][k], float)})
