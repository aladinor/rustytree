import icechunk, time, json, collections, asyncio, statistics as st
import zstandard as zstd
repo = icechunk.Repository.open(icechunk.s3_storage(bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True))
s = repo.readonly_session(branch="main")
d = repo.inspect_snapshot(s.snapshot_id)
nodes=d["nodes"]; man=d["manifests"]
arr=[n for n in nodes if n["node_type"]=="array"]
nref=[len(n.get("manifest_refs") or []) for n in arr]
print("arrays",len(arr),"groups",len(nodes)-len(arr),"manifest files",len(man),"total refs in nodes",sum(nref))
print("refs per array: max",max(nref),"median",st.median(nref),"arrays with >1:",sum(1 for x in nref if x>1), "with >100:",sum(1 for x in nref if x>100))
top=sorted(arr,key=lambda n:-len(n.get("manifest_refs") or []))[:3]
for n in top: print(n["path"], n["shape"], len(n["manifest_refs"]), n["manifest_refs"][:2], n["manifest_refs"][-1])
sz=[m["size_bytes"] for m in man]; nr=[m["num_chunk_refs"] for m in man]
print("manifest bytes total %.1f MB, median %d, max %d; chunk refs total %d, median %d, max %d"%(sum(sz)/1e6,st.median(sz),max(sz),sum(nr),st.median(nr),max(nr)))
print("metadata keys", list(d["metadata"].keys()), "metadata json bytes", len(json.dumps(d["metadata"])))
from zarr.core.buffer import default_buffer_prototype
proto=default_buffer_prototype(); store=s.store
async def allmeta():
    bufs=await asyncio.gather(*[store.get((n["path"].strip("/")+"/zarr.json").lstrip("/"),proto) for n in nodes])
    return [b.to_bytes() for b in bufs]
metas=asyncio.run(allmeta())
raw=b"".join(metas)
c=zstd.ZstdCompressor(level=3)
print("zarr.json total raw %.0f KB, zstd %.0f KB"%(len(raw)/1e3,len(c.compress(raw))/1e3))
mj=json.dumps(d["metadata"]).encode()
print("commit metadata raw %.0f KB zstd %.0f KB"%(len(mj)/1e3,len(c.compress(mj))/1e3))
json.dump([m.decode() for m in metas], open("metas.json","w"))
