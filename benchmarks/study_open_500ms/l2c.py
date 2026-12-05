import sys, time, asyncio, warnings; warnings.filterwarnings("ignore")
import icechunk, mopen
store = mopen.store(sys.argv[1]); ps = store._store
async def run():
    # warm: make sure snapshot is in icechunk-python's memory
    [x async for x in ps.list_dir("")]
    out = {}
    for rep in range(4):
        t0=time.perf_counter()
        groups=[""]; level=[""]; arrays=[]; t_list=0; t_get=0; ncalls=0
        metas={}
        while level:
            t=time.perf_counter()
            async def ld(p): return p,[x async for x in ps.list_dir(p)]
            res=await asyncio.gather(*[ld(p) for p in level]); ncalls+=len(level)
            t_list+=time.perf_counter()-t
            nxt=[f"{p}/{n}".lstrip("/") for p,names in res for n in names if n not in ("zarr.json","c")]
            t=time.perf_counter()
            vals=await ps.get_partial_values([(f"{p}/zarr.json",(None,None)) for p in nxt])
            t_get+=time.perf_counter()-t
            level=[]
            for p,v in zip(nxt,vals):
                metas[p]=v
                if b'"node_type":"group"' in bytes(v)[:400].replace(b" ",b"") or b'"group"' in bytes(v)[-60:]: level.append(p)
        out=dict(total=time.perf_counter()-t0, list=t_list, get=t_get, list_calls=ncalls, nodes=len(metas)+1, bytes=sum(len(bytes(v)) for v in metas.values()))
        # sequential list_dir, single known-keys bulk get
        t=time.perf_counter()
        keys=[f"{p}/zarr.json" for p in metas]
        vals=await ps.get_partial_values([(k,(None,None)) for k in keys])
        out["one_bulk_get_all"]=time.perf_counter()-t
        t=time.perf_counter()
        for p in [""]+[p for p in metas][:0]: pass
        print({k:(round(v*1000,1) if isinstance(v,float) else v) for k,v in out.items()})
asyncio.run(run())
