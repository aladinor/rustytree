"""Shared: open the local KLOT mirror quietly (no manifest preload)."""
import icechunk
def store(path):
    cfg = icechunk.RepositoryConfig(manifest=icechunk.ManifestConfig(preload=icechunk.ManifestPreloadConfig(max_total_refs=0)))
    return icechunk.Repository.open(icechunk.local_filesystem_storage(path), config=cfg).readonly_session("main").store
