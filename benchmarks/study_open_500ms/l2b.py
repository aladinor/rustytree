import icechunk, time, json, asyncio, inspect
repo = icechunk.Repository.open(icechunk.s3_storage(bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True))
s = repo.readonly_session(branch="main")
store = s.store; ps = store._store
print([ (n, str(getattr(type(ps),n).__doc__)[:80]) for n in ("list_dir","list_prefix","get_partial_values","list","getsize_prefix")])
time.sleep(1.0)
async def walk():
    t=time.perf_counter()
    nodes=[""]; level=[""]; metas={}
    while level:
        async def ld(p):
            return p,[x async for x in ps.list_dir(p)]
        res=await asyncio.gather(*[ld(p) for p in level])
        nxt=[f"{p}/{n}".lstrip("/") for p,names in res for n in names if n not in ("zarr.json","c")]
        vals=await ps.get_partial_values([(f"{p}/zarr.json",(None,None)) for p in nxt])
        level=[]
        for p,v in zip(nxt,vals):
            metas[p]=v
            if v is not None and b'"node_type":"group"' in bytes(v).replace(b" ",b""): level.append(p)
        nodes+=nxt
    return time.perf_counter()-t, len(nodes), len(level)
for i in range(4):
    try: print(asyncio.run(walk()))
    except Exception as e: print("ERR", type(e), str(e)[:300]); break
