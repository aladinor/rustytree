//! Process-global Tokio runtime.
//!
//! rustytree owns two multi-threaded runtimes for the lifetime of the
//! process. This one, the main runtime, runs the hierarchy walk and the I/O
//! of lazy chunk reads triggered by indexing into a `BackendArray`; its
//! blocking pool, which runs every file operation of a local store, keeps at
//! most [`BLOCKING_THREADS`] threads. The decode runtime
//! (`chunk_tasks::decode_runtime`, one worker per logical CPU, at most 16)
//! runs nothing but CPU work (chunk decodes, and the icechunk walk's array
//! builds), and is built on the first read of more than one chunk or the
//! first icechunk open of a group holding arrays. The `PyO3`
//! entry points cross the FFI boundary once per call, releasing the GIL via
//! `Python::allow_threads(...)` before invoking `runtime.block_on(...)`.
//!
//! Initialised on first access via `OnceLock`; never torn down.
//!
//! **Not fork-safe.** A tokio runtime's worker/IO-driver threads do not survive
//! `fork()`, so a process that inherited an already-built runtime would hang on
//! `block_on`. A read of more than one chunk needs the workers of both
//! runtimes (its chunks are tasks), so in a forked child it always hangs, even
//! on a local store. `dask.distributed` uses the `spawn` start-method by default (a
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
/// then read), and the walk of a plain Zarr store reads the `zarr.json` of
/// every group and array at once, so without a cap an open of a 200-group
/// local store started about 500 threads (#146). Jobs beyond the cap wait in
/// tokio's queue for a free thread. The queue is shared with every other
/// `spawn_blocking` job on this runtime: icechunk's own (asset decodes) and
/// hyper's DNS lookups.
///
/// A fixed constant, like zarr-python's single executor for local file I/O.
/// It is at least [`READ_CONCURRENCY`], so the chunk fetches of one
/// multi-chunk read of a local store (at most that many in flight, each one
/// blocking job at a time) never wait for a thread when nothing else runs.
///
/// [`READ_CONCURRENCY`]: crate::chunk_tasks::READ_CONCURRENCY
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
}
