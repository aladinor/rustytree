//! Process-global Tokio runtime.
//!
//! rustytree owns two multi-threaded runtimes for the lifetime of the
//! process. This one, the main runtime, runs the hierarchy walk and the I/O
//! of lazy chunk reads triggered by indexing into a `BackendArray`; its
//! blocking pool, which runs every file operation of a local store, keeps at
//! most [`BLOCKING_THREADS`] threads. The decode runtime
//! (`chunk_tasks::decode_runtime`, one worker per logical CPU, at most 16)
//! runs nothing but CPU work (chunk decodes, and the icechunk walk's array
//! builds), and is built on the first read of several chunks or of a shard
//! inner chunk by inner chunk, or the first icechunk open of a group holding
//! arrays. The `PyO3`
//! entry points cross the FFI boundary once per call, releasing the GIL via
//! `Python::allow_threads(...)` before invoking `runtime.block_on(...)`.
//!
//! Initialised on first access via `OnceLock`; never torn down.
//!
//! **Not fork-safe.** A tokio runtime's worker/IO-driver threads do not survive
//! `fork()`, so a process that inherited an already-built runtime can hang on
//! `block_on`. No read is safe in a process forked after an open. Forked right
//! after it, every read tried hung, also on a local store: several chunks, one
//! chunk, and a shard read inner chunk by inner chunk or decoded whole. Which
//! reads hang depends on when the fork comes and what the parent read before it
//! (some small reads returned when forked 15 s later), so do not rely on any of
//! them. `dask.distributed` uses the `spawn` start-method by default (a
//! fresh interpreter per worker), which sidesteps this entirely and is the
//! supported path for issue #44. Fork-based multiprocessing (e.g.
//! `multiprocessing` / `ProcessPoolExecutor` with the Linux-default `fork`
//! start-method) after a store has been opened is unsupported. Making the
//! runtimes survive fork (rebuild both this runtime and
//! `chunk_tasks::decode_runtime` on a PID change, and route `read_subset`
//! through `handle()` instead of a cached `Handle`) is tracked as a
//! follow-up.

use std::io::Write;
use std::sync::OnceLock;
use std::time::Instant;
use tokio::runtime::{Builder, Runtime};

static RUNTIME: OnceLock<Runtime> = OnceLock::new();

/// The most blocking threads the main runtime keeps at once (tokio's default
/// is 512).
///
/// `object_store`'s `LocalFileSystem` runs every file operation of a local
/// store as a `spawn_blocking` job on this runtime (a `get` is two: open,
/// then read), and the walk of a plain Zarr store read the `zarr.json` of
/// every group and array at once (before #177), so without a cap an open of
/// a large local store started hundreds of threads (#146; measured in
/// `docs/architecture.md`, *Concurrency model*). Jobs beyond the cap wait in
/// tokio's queue for a free thread. The queue is shared with every other
/// `spawn_blocking` job on this runtime: icechunk's own (asset decodes) and
/// hyper's DNS lookups.
///
/// A fixed constant, like zarr-python's single executor for local file I/O.
/// A single read of a local store never needs more threads than this, so
/// with nothing else running its requests never wait for one (each request
/// is one blocking job at a time):
/// - a multi-chunk read of an unsharded array keeps at most
///   [`READ_CONCURRENCY`] chunk fetches in flight (asserted below);
/// - a read of a sharded array by inner chunk keeps up to
///   [`RANGE_CONCURRENCY`] ranged requests per shard in flight, and zarrs's
///   split of [`READ_CONCURRENCY`] between shards and inner chunks
///   (`concurrency_chunks_and_codec`) puts at most 4 shards in flight when
///   a shard has 8 or more inner chunks, and more shards only when each has
///   fewer inner chunks (so fewer requests): at most 40 requests in all.
///   That bound rests on zarrs's split, not on a constant of ours; the test
///   `partial_shard_reads_stay_under_the_cap` checks it.
///
/// [`READ_CONCURRENCY`]: crate::chunk_tasks::READ_CONCURRENCY
/// [`RANGE_CONCURRENCY`]: crate::shards::RANGE_CONCURRENCY
pub(crate) const BLOCKING_THREADS: usize = 64;

const _: () = assert!(BLOCKING_THREADS >= crate::chunk_tasks::READ_CONCURRENCY);

/// Returns a reference to the process-global Tokio runtime, initialising it
/// on first call.
///
/// # Panics
/// Panics if the runtime cannot be constructed (e.g. the OS refuses to spawn
/// the worker thread pool). This is unrecoverable; the only sensible response
/// is to surface it as a panic and let Python translate it into `PanicException`.
pub(crate) fn handle() -> &'static Runtime {
    RUNTIME.get_or_init(|| {
        Builder::new_multi_thread()
            .enable_all()
            .thread_name("rustytree-tokio")
            .max_blocking_threads(BLOCKING_THREADS)
            .build()
            .expect("rustytree: failed to start Tokio runtime")
    })
}

/// Whether `RUSTYTREE_TIMING` was set (to any value) when first checked.
///
/// Read once per process and cached, so a span costs one boolean load when
/// timing is off. Changing the variable after the first open has no effect.
fn timing_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUSTYTREE_TIMING").is_some())
}

/// Print one open-path timing span to stderr when `RUSTYTREE_TIMING` is set.
///
/// The line reads `[rustytree timing] <label>: <seconds>s`, with the time
/// elapsed since `start` to three decimals. Opt-in instrumentation for the
/// open-path work under issue #98; prints nothing when the variable is unset.
///
/// A failed write (stderr closed, or a pipe whose reader has gone) is
/// ignored on purpose: unlike `eprintln!`, which panics on a write error,
/// a diagnostic line that cannot be written must never fail the open it
/// measures.
pub(crate) fn timing(label: &str, start: Instant) {
    if timing_enabled() {
        let _ = writeln!(
            std::io::stderr().lock(),
            "[rustytree timing] {label}: {:.3}s",
            start.elapsed().as_secs_f64()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_is_idempotent() {
        let a = handle();
        let b = handle();
        assert!(
            std::ptr::eq(a, b),
            "OnceLock should hand back the same runtime"
        );
    }

    #[test]
    fn handle_runs_a_future() {
        let value = handle().block_on(async { 42_u32 });
        assert_eq!(value, 42);
    }

    /// More blocking jobs than [`BLOCKING_THREADS`] (as a local store's file
    /// reads are) never run on more threads than that at once: the rest wait
    /// in the queue, and every job still runs (#146).
    #[test]
    fn blocking_jobs_run_at_most_blocking_threads_at_once() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let running = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        let jobs: Vec<_> = (0..2 * BLOCKING_THREADS)
            .map(|_| {
                let running = Arc::clone(&running);
                let most = Arc::clone(&most);
                handle().spawn_blocking(move || {
                    let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                    most.fetch_max(now, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(50));
                    running.fetch_sub(1, Ordering::SeqCst);
                })
            })
            .collect();
        handle().block_on(async {
            for job in jobs {
                job.await.expect("blocking job panicked");
            }
        });
        let most = most.load(Ordering::SeqCst);
        assert!(
            most <= BLOCKING_THREADS,
            "{most} blocking jobs ran at once, cap {BLOCKING_THREADS}"
        );
    }

    /// The most ranged requests one read of a sharded array by inner chunk
    /// keeps in flight fits under [`BLOCKING_THREADS`]: shards in flight
    /// (zarrs's split of [`READ_CONCURRENCY`], as `array::split_concurrency`
    /// computes it, with the sharding codec's recommended concurrency of up
    /// to one per inner chunk) times the requests per shard (at most
    /// [`RANGE_CONCURRENCY`], and never more than the inner chunks).
    ///
    /// [`READ_CONCURRENCY`]: crate::chunk_tasks::READ_CONCURRENCY
    /// [`RANGE_CONCURRENCY`]: crate::shards::RANGE_CONCURRENCY
    #[test]
    fn partial_shard_reads_stay_under_the_cap() {
        use crate::chunk_tasks::READ_CONCURRENCY;
        use crate::shards::RANGE_CONCURRENCY;
        use zarrs::array::CodecOptions;
        use zarrs::array::concurrency::{RecommendedConcurrency, concurrency_chunks_and_codec};

        let mut most = 0;
        for inner_chunks in 1..=256 {
            for shards in 2..=256 {
                let (in_flight, _) = concurrency_chunks_and_codec(
                    READ_CONCURRENCY,
                    shards,
                    &CodecOptions::default(),
                    &RecommendedConcurrency::new_maximum(inner_chunks),
                );
                most = most.max(in_flight * RANGE_CONCURRENCY.min(inner_chunks));
            }
        }
        assert_eq!(most, 4 * RANGE_CONCURRENCY, "the bound the docs state");
        assert!(most <= BLOCKING_THREADS);
    }
}
