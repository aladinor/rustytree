//! Running the chunks of one read as runtime tasks (#97).
//!
//! `read_subset` runs its read with `runtime.block_on` on the calling thread.
//! A future polled by `block_on` runs on that thread, so a multi-chunk read
//! that is one future (zarrs's own `async_retrieve_array_subset`, or a
//! `buffer_unordered` stream) fetches its chunks concurrently but decodes them
//! one after another on the caller, and polls no fetch while it decodes. The
//! read is then capped by one core. Here each chunk is fetched in its own
//! runtime task and decoded on a runtime of its own (so a decode never holds
//! a worker thread of the main runtime), and the calling thread only waits
//! and collects.
//!
//! - [`run_chunk_tasks`] runs the tasks, at most [`READ_CONCURRENCY`] at once,
//!   hands what they send ([`Parts`]) to the calling future as it arrives,
//!   and turns the first failure into the read's result.
//! - [`Decoder`] runs their decodes on [`decode_runtime`], at most one per
//!   logical CPU at once, and never more than [`MAX_DECODERS`]. The icechunk
//!   walk runs its per-group array builds the same way (#137).
//! - [`OutputBytes`] is the output of a read whose chunks are decoded straight
//!   into it, each task writing its own part through a zarrs
//!   `ArrayBytesFixedDisjointView`.

use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock};
use std::task::Poll;

use tokio::runtime::{Builder, Runtime};
use tokio::sync::{Semaphore, mpsc};
use tokio::task::{JoinError, JoinSet};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::ArrayError;

/// How many chunks of one read are in flight (being fetched or decoded) at
/// once, at most.
///
/// A fixed constant, independent of the CPU count and of `max_concurrency`
/// (which bounds the open, not reads). With fewer chunks in flight a remote
/// read waits on the network between decodes; with more, each fetch shares
/// the link with more others and memory grows by one encoded chunk per task
/// (decoded chunks are bounded by [`Decoder`] instead).
/// 32 is the value measured for #97.
pub(crate) const READ_CONCURRENCY: usize = 32;

/// How many values the chunk tasks of one read may have sent to it and not
/// yet had consumed ([`Parts`]). A task that finds them all taken waits to
/// send, and starts no decode meanwhile (decode slots already granted to its
/// queued decodes stay unused until it goes on).
///
/// When the calling thread copies more slowly than the decode threads decode,
/// the values waiting here and in the tasks are what a read holds besides its
/// output and the fetched shards ([`Decoder::most_parts_waiting`]). On a #212
/// experiment build, 1, 2 and 4 gave a 64 MiB shard of zstd inner chunks the
/// same peak and 16 a higher one, at the same read time.
const PARTS_IN_FLIGHT: usize = 4;

/// Where a chunk task of [`run_chunk_tasks`] sends what it reads, as it reads
/// it: each value reaches the read's `consume` on the calling future while
/// the task goes on (#212).
pub(crate) struct Parts<T>(mpsc::Sender<T>);

impl<T> Parts<T> {
    /// Send `value` to the read, waiting while [`PARTS_IN_FLIGHT`] values are
    /// waiting to be consumed.
    pub(crate) async fn send(&self, value: T) -> Result<(), ArrayError> {
        // The receiver lives until `run_chunk_tasks` returns, and no task
        // outlives that call, so this fails only if the read has already
        // ended (a runtime shutting down).
        self.0.send(value).await.map_err(|_| outlived_read())
    }
}

/// The error of a chunk task found still running, or still holding the
/// read's output, after its read has ended. `run_chunk_tasks` awaits every
/// task before it returns, so this is reported rather than expected.
pub(crate) fn outlived_read() -> ArrayError {
    ArrayError::Other("rustytree: a chunk task outlived its read".to_owned())
}

/// What [`run_chunk_tasks`] waits for next.
enum Event<T> {
    /// A value a task sent.
    Sent(T),
    /// A task returned, or did not (it panicked or was cancelled).
    Joined(Result<Result<(), ArrayError>, JoinError>),
    /// No task is left.
    Done,
}

/// Run `task(item, parts)` for every item of `items` as a runtime task, at
/// most `limit` at once, and hand each value a task sends to `parts` to
/// `consume`, on the calling future, as it arrives: while the tasks run, not
/// once they have finished (#212).
///
/// The first error, from a task or from `consume`, ends the read: the tasks
/// still running are aborted and awaited, so none outlives this call, and the
/// error is returned. (A decode a task already started on the decode runtime
/// cannot be aborted; it finishes after the call and frees what it holds,
/// see [`Decoder`].) A task that panics is awaited the same way and its
/// panic is resumed here, on the calling thread, so it reaches Python as a
/// `PanicException`, as a panic in a read on the calling thread always has.
/// Nothing is returned as a success unless every task succeeded and every
/// value they sent was consumed.
///
/// A task may also deliver nothing through `parts` and write its result
/// elsewhere, as `read_whole_chunks` decodes into a shared [`OutputBytes`].
///
/// Must run inside the runtime (under `block_on` or in a task): the tasks
/// are spawned on the current runtime.
pub(crate) async fn run_chunk_tasks<I, T, Fut>(
    items: impl IntoIterator<Item = I>,
    limit: usize,
    mut task: impl FnMut(I, Parts<T>) -> Fut,
    mut consume: impl FnMut(T) -> Result<(), ArrayError>,
) -> Result<(), ArrayError>
where
    Fut: Future<Output = Result<(), ArrayError>> + Send + 'static,
    T: Send + 'static,
{
    let (sender, mut sent) = mpsc::channel(PARTS_IN_FLIGHT);
    let mut items = items.into_iter();
    let mut tasks = JoinSet::new();
    for item in items.by_ref().take(limit.max(1)) {
        tasks.spawn(task(item, Parts(sender.clone())));
    }
    loop {
        // A task that returned first, so the next one starts at once even
        // while values keep arriving faster than they are consumed; what it
        // sent stays queued. `sent` never ends here: `sender` is held until
        // this call returns.
        let event = std::future::poll_fn(|cx| match tasks.poll_join_next(cx) {
            Poll::Ready(Some(joined)) => Poll::Ready(Event::Joined(joined)),
            Poll::Ready(None) => Poll::Ready(Event::Done),
            Poll::Pending => sent.poll_recv(cx).map(|value| match value {
                Some(value) => Event::Sent(value),
                // Unreachable while `sender` is held; wait for the tasks.
                None => Event::Done,
            }),
        })
        .await;
        let outcome = match event {
            Event::Sent(value) => consume(value),
            Event::Done => break,
            Event::Joined(Ok(result)) => result.map(|()| {
                if let Some(item) = items.next() {
                    tasks.spawn(task(item, Parts(sender.clone())));
                }
            }),
            Event::Joined(Err(err)) => Err(task_failure(err, &mut tasks).await),
        };
        if let Err(err) = outcome {
            tasks.abort_all();
            if let Some(panic) = drain(&mut tasks).await {
                std::panic::resume_unwind(panic);
            }
            return Err(err);
        }
    }
    // Every task has returned, so all it sent is waiting here.
    while let Ok(value) = sent.try_recv() {
        consume(value)?;
    }
    Ok(())
}

/// A task that did not return: resume its panic once the others are done, or
/// report it cancelled. Only this module aborts a task, after the read has
/// already failed, so a cancelled task here means the runtime is shutting
/// down.
async fn task_failure(err: JoinError, tasks: &mut JoinSet<Result<(), ArrayError>>) -> ArrayError {
    if err.is_panic() {
        tasks.abort_all();
        drain(tasks).await;
        std::panic::resume_unwind(err.into_panic());
    }
    ArrayError::Other(format!("rustytree: a chunk read was cancelled: {err}"))
}

/// Await every task left in `tasks`, discarding results, and return the
/// payload of the first that panicked, if any.
async fn drain(
    tasks: &mut JoinSet<Result<(), ArrayError>>,
) -> Option<Box<dyn std::any::Any + Send>> {
    let mut panic = None;
    while let Some(joined) = tasks.join_next().await {
        if let Err(err) = joined
            && err.is_panic()
            && panic.is_none()
        {
            panic = Some(err.into_panic());
        }
    }
    panic
}

/// The most decodes that run at once, on any host: the decode runtime's
/// thread count and the per-read cap of [`Decoder`].
///
/// Each decode thread holds one decode's working set (the decoded chunk and
/// its intermediate buffers, which its allocator arena keeps afterwards), so
/// what a read holds in decoded form grows with the decoder count. The cap
/// bounds it on any host. On a 12-CPU laptop (where the count is 12, under
/// the cap) the cap costs nothing; a cap of 8 there cost about 6 % of a
/// whole-chunk read. The cost above 16 CPUs was not measured.
const MAX_DECODERS: usize = 16;

/// How many decodes run at once on a host with `cpus` logical CPUs: one per
/// logical CPU, at least 1 and at most [`MAX_DECODERS`].
fn decoder_count(cpus: usize) -> usize {
    cpus.clamp(1, MAX_DECODERS)
}

/// [`decoder_count`] for this host. Logical CPUs come from
/// `available_parallelism()`, which follows cgroup CPU quotas. Asked once a
/// process: the answer takes several file reads on Linux, too many for every
/// small read, and [`decode_runtime`] keeps the thread count it started with
/// anyway.
fn decoders() -> usize {
    static DECODERS: OnceLock<usize> = OnceLock::new();
    *DECODERS.get_or_init(|| {
        decoder_count(std::thread::available_parallelism().map_or(1, NonZeroUsize::get))
    })
}

/// The threads every chunk decode runs on: a runtime of its own, with one
/// worker thread per logical CPU up to [`MAX_DECODERS`], that runs nothing
/// but CPU work: chunk decodes, and at an icechunk open the build of each
/// group's arrays from the snapshot (`walk.rs`, #137). Those builds are
/// synchronous and do no I/O; run as one `spawn_blocking` job per group,
/// they made tokio's blocking pool start a thread for nearly every group.
///
/// A decode takes milliseconds of CPU per chunk. On the main runtime's
/// workers it would hold a worker that long, and with every worker decoding,
/// the fetches of this read and the tasks of any other read would wait for
/// one to come free (#97). On tokio's blocking pool the workers stay free, but
/// the decodes spread over every pool thread (local file reads use the pool
/// too), and each thread's allocator arena keeps the buffers of the last
/// decode it ran (on a 12-CPU laptop, a 0.9 MB cut from 200 chunks of 480 KB
/// grew peak RSS by 60 to 89 MB that way; see `docs/architecture.md`). Here the
/// decodes stay on a fixed set of threads, so at most one decode's buffers
/// per decode thread are kept, and the main runtime's workers stay free for
/// I/O. Built on first use and never torn down; like the main runtime it is
/// not fork-safe.
fn decode_runtime() -> &'static Runtime {
    static DECODE: OnceLock<Runtime> = OnceLock::new();
    DECODE.get_or_init(|| {
        Builder::new_multi_thread()
            .worker_threads(decoders())
            .thread_name("rustytree-decode")
            .build()
            .expect("rustytree: failed to start the decode runtime")
    })
}

/// Where the chunk tasks of one read decode: on [`decode_runtime`], at most
/// `limit` decodes of this read at once.
///
/// [`Decoder::for_tasks`] allows [`decoders`], as many as the decode runtime
/// has threads; more queued at once would only make another read's
/// decodes wait behind this one's. [`Decoder::run`] runs other CPU work
/// the same way (the icechunk walk's array builds).
///
/// A decode cannot be interrupted: one that is running when its task is
/// aborted finishes on its own and then frees what it holds, its slot
/// included. A panic in a decode is resumed in its task, and from there on
/// the caller (see [`run_chunk_tasks`]).
#[derive(Clone)]
pub(crate) struct Decoder {
    slots: Arc<Semaphore>,
    /// The slots `slots` started with.
    limit: usize,
}

impl Decoder {
    /// A decoder for a read running `tasks` chunk tasks at once: at most
    /// [`decoders`] decodes, and no more than there are tasks.
    pub(crate) fn for_tasks(tasks: usize) -> Self {
        Self::with_limit(decoders().min(tasks))
    }

    fn with_limit(limit: usize) -> Self {
        let limit = limit.max(1);
        Self {
            slots: Arc::new(Semaphore::new(limit)),
            limit,
        }
    }

    /// How many decodes of this decoder run at once, at most.
    pub(crate) fn slots(&self) -> usize {
        self.limit
    }

    /// The most decoded values a task of [`run_chunk_tasks`] decoding with
    /// this decoder can hold, not yet consumed, while it sends them one by
    /// one: those waiting in the channel ([`PARTS_IN_FLIGHT`]), the one it
    /// is waiting to send, and one a slot for the decodes that finish
    /// meanwhile.
    pub(crate) fn most_parts_waiting(&self) -> usize {
        PARTS_IN_FLIGHT + 1 + self.limit
    }

    /// Run `decode` on [`decode_runtime`] once a slot is free, and wait for
    /// it.
    pub(crate) async fn decode<R: Send + 'static>(
        &self,
        decode: impl FnOnce() -> Result<R, ArrayError> + Send + 'static,
    ) -> Result<R, ArrayError> {
        match self.run(decode).await {
            Ok(result) => result,
            Err(err) if err.is_panic() => std::panic::resume_unwind(err.into_panic()),
            Err(err) => Err(ArrayError::Other(format!(
                "rustytree: a chunk decode was cancelled: {err}"
            ))),
        }
    }

    /// Run `work` on [`decode_runtime`] once a slot is free, and wait for it.
    /// The error is the `JoinError` of work that did not return: it panicked,
    /// or the runtime is shutting down.
    pub(crate) async fn run<R: Send + 'static>(
        &self,
        work: impl FnOnce() -> R + Send + 'static,
    ) -> Result<R, JoinError> {
        // `acquire_owned` fails only on a closed semaphore, and these slots
        // are never closed. Were it to fail, the work would still run, only
        // without a slot.
        let slot = Arc::clone(&self.slots).acquire_owned().await;
        decode_runtime()
            .spawn(async move {
                let _slot = slot;
                work()
            })
            .await
    }
}

/// The output bytes of a read whose chunks are decoded straight into it by
/// several tasks at once, each into its own part.
///
/// Each task holds an `Arc<OutputBytes>` and writes through a zarrs
/// `ArrayBytesFixedDisjointView` made from [`OutputBytes::cells`]; the views'
/// subsets must not overlap (the `unsafe` contract of
/// `ArrayBytesFixedDisjointView::new`). The allocation belongs to this value
/// and is freed when the last `Arc` drops, so a task that is still running
/// when the read gives up (an aborted task finishing its decode, a read that
/// unwinds) never writes into freed memory.
pub(crate) struct OutputBytes {
    /// The whole allocation. Its lifetime is really that of `self`;
    /// [`OutputBytes::cells`] hands it out tied to `&self`.
    cells: UnsafeCellSlice<'static, u8>,
}

impl OutputBytes {
    /// `len` zero bytes. A large zeroed allocation usually comes from the
    /// allocator as fresh, already zeroed pages, with no pass over the bytes.
    pub(crate) fn zeroed(len: usize) -> Self {
        Self {
            cells: UnsafeCellSlice::new(Box::leak(vec![0; len].into_boxed_slice())),
        }
    }

    /// The bytes, for making disjoint views into them.
    pub(crate) fn cells(&self) -> UnsafeCellSlice<'_, u8> {
        self.cells
    }

    /// The bytes as a `Vec`. Taking `self` by value proves no task holds it,
    /// so no view into it is left.
    pub(crate) fn into_vec(self) -> Vec<u8> {
        let mut this = std::mem::ManuallyDrop::new(self);
        // SAFETY: called once (`this` is never dropped), with `self` owned
        // here, so no other reference to the bytes exists.
        unsafe { this.take_allocation() }.into_vec()
    }

    /// Reclaim the allocation leaked in [`OutputBytes::zeroed`].
    ///
    /// # Safety
    /// At most once per value, and only when no view into the bytes is left.
    unsafe fn take_allocation(&mut self) -> Box<[u8]> {
        // SAFETY: the caller guarantees no other reference into the bytes,
        // so this exclusive one is the only one.
        let bytes: &mut [u8] = unsafe { self.cells.index_mut(..) };
        // SAFETY: `bytes` spans exactly the boxed slice leaked in `zeroed`,
        // whose ownership `self` held until now.
        unsafe { Box::from_raw(std::ptr::from_mut(bytes)) }
    }
}

impl Drop for OutputBytes {
    fn drop(&mut self) {
        // SAFETY: drop runs once, when the last owner lets go, so no task and
        // no view holds the bytes any more.
        drop(unsafe { self.take_allocation() });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use zarrs::array::ArrayError;

    use super::{
        Decoder, MAX_DECODERS, OutputBytes, PARTS_IN_FLIGHT, Parts, decoder_count, run_chunk_tasks,
    };

    fn failed(what: &str) -> ArrayError {
        ArrayError::Other(what.to_owned())
    }

    /// Every task runs, at most `limit` at once, and every result is
    /// consumed.
    #[test]
    fn runs_every_item_within_the_limit() {
        crate::runtime::handle().block_on(async {
            let running = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let mut seen = Vec::new();
            run_chunk_tasks(
                0..40_u32,
                3,
                |item, parts| {
                    let (running, peak) = (running.clone(), peak.clone());
                    async move {
                        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(now, Ordering::SeqCst);
                        tokio::task::yield_now().await;
                        running.fetch_sub(1, Ordering::SeqCst);
                        parts.send(item).await
                    }
                },
                |item| {
                    seen.push(item);
                    Ok(())
                },
            )
            .await
            .expect("all succeed");
            seen.sort_unstable();
            assert_eq!(seen, (0..40).collect::<Vec<_>>());
            assert!(peak.load(Ordering::SeqCst) <= 3);
        });
    }

    /// The first failure is the result, and no task is left running when
    /// the call returns: the slow tasks are aborted and awaited, so their
    /// guards have dropped by then.
    #[test]
    fn a_failure_aborts_and_awaits_the_others() {
        /// Counts itself in `alive` from creation to drop. It is made when
        /// the task is made and moved into its future, so a task aborted
        /// before its first poll drops it too.
        struct Alive(Arc<AtomicUsize>);
        impl Alive {
            fn new(alive: &Arc<AtomicUsize>) -> Self {
                alive.fetch_add(1, Ordering::SeqCst);
                Self(Arc::clone(alive))
            }
        }
        impl Drop for Alive {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        crate::runtime::handle().block_on(async {
            let alive = Arc::new(AtomicUsize::new(0));
            let err = run_chunk_tasks(
                0..8_u32,
                8,
                |item, _: Parts<()>| {
                    let guard = Alive::new(&alive);
                    async move {
                        let _guard = guard;
                        if item == 5 {
                            return Err(failed("chunk 5"));
                        }
                        // Never finishes on its own: only the abort ends it.
                        std::future::pending::<()>().await;
                        Ok(())
                    }
                },
                |()| Ok(()),
            )
            .await
            .expect_err("chunk 5 fails");
            assert_eq!(err.to_string(), "chunk 5");
            assert_eq!(alive.load(Ordering::SeqCst), 0);
        });
    }

    /// What a task sends is consumed while the task is still running, not
    /// once it returns (#212): each task sends a value, then waits until
    /// `consume` has seen it. Collected until the task returned instead, the
    /// read would never end, so the read runs on a thread of its own and the
    /// test fails after a timeout.
    #[test]
    fn what_a_task_sends_is_consumed_before_it_returns() {
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = crate::runtime::handle().block_on(async {
                let seen: Vec<Arc<tokio::sync::Notify>> = (0..4)
                    .map(|_| Arc::new(tokio::sync::Notify::new()))
                    .collect();
                let mut consumed = Vec::new();
                run_chunk_tasks(
                    0..4_usize,
                    4,
                    |item, parts| {
                        let seen = Arc::clone(&seen[item]);
                        async move {
                            parts.send(item).await?;
                            seen.notified().await;
                            Ok(())
                        }
                    },
                    |item| {
                        // `notify_one` stores a permit when the task is not
                        // waiting yet.
                        seen[item].notify_one();
                        consumed.push(item);
                        Ok(())
                    },
                )
                .await
                .map(|()| consumed)
            });
            let _ = done.send(result);
        });
        let mut consumed = finished
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the read ends: each value is consumed while its task waits")
            .expect("all succeed");
        consumed.sort_unstable();
        assert_eq!(consumed, vec![0, 1, 2, 3]);
    }

    /// A task may send more values than wait at once: it waits for room, and
    /// every value is consumed exactly once.
    #[test]
    fn a_task_sends_more_than_the_channel_holds() {
        let sends = 4 * PARTS_IN_FLIGHT;
        crate::runtime::handle().block_on(async {
            let mut consumed = Vec::new();
            run_chunk_tasks(
                0..3_usize,
                2,
                |item, parts| async move {
                    for k in 0..sends {
                        parts.send((item, k)).await?;
                    }
                    Ok(())
                },
                |value| {
                    consumed.push(value);
                    Ok(())
                },
            )
            .await
            .expect("all succeed");
            consumed.sort_unstable();
            let expected: Vec<_> = (0..3)
                .flat_map(|item| (0..sends).map(move |k| (item, k)))
                .collect();
            assert_eq!(consumed, expected);
        });
    }

    /// A task that fails after sending values fails the read, even though
    /// what it sent was consumed.
    #[test]
    fn a_task_that_fails_after_sending_fails_the_read() {
        crate::runtime::handle().block_on(async {
            let err = run_chunk_tasks(
                0..1_u32,
                1,
                |item, parts| async move {
                    parts.send(item).await?;
                    Err(failed("after a part"))
                },
                |_| Ok(()),
            )
            .await
            .expect_err("the task fails");
            assert_eq!(err.to_string(), "after a part");
        });
    }

    /// A failure in `consume` ends the read the same way.
    #[test]
    fn a_consume_failure_is_the_result() {
        crate::runtime::handle().block_on(async {
            let err = run_chunk_tasks(
                0..4_u32,
                2,
                |item, parts| async move { parts.send(item).await },
                |_| Err(failed("copy")),
            )
            .await
            .expect_err("consume fails");
            assert_eq!(err.to_string(), "copy");
        });
    }

    /// A panic in a task is not swallowed: it is resumed on the caller.
    #[test]
    fn a_panic_in_a_task_reaches_the_caller() {
        let result = std::panic::catch_unwind(|| {
            crate::runtime::handle().block_on(async {
                run_chunk_tasks(
                    0..4_u32,
                    4,
                    |item, _: Parts<()>| async move {
                        assert!(item != 2, "chunk task panicked");
                        Ok(())
                    },
                    |()| Ok(()),
                )
                .await
            })
        });
        let payload = result.expect_err("the panic propagates");
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied());
        assert_eq!(message, Some("chunk task panicked"));
    }

    /// No items, no tasks.
    #[test]
    fn no_items_is_a_success() {
        crate::runtime::handle().block_on(async {
            run_chunk_tasks(
                std::iter::empty::<u32>(),
                4,
                |_, _: Parts<()>| async { Ok(()) },
                |()| Ok(()),
            )
            .await
            .expect("nothing to do");
        });
    }

    /// One decode per logical CPU, at least 1 and at most `MAX_DECODERS`.
    #[test]
    fn decoder_count_follows_the_cpus_up_to_the_cap() {
        assert_eq!(MAX_DECODERS, 16);
        for (cpus, decoders) in [
            (0, 1),
            (1, 1),
            (4, 4),
            (12, 12),
            (16, 16),
            (17, 16),
            (64, 16),
        ] {
            assert_eq!(decoder_count(cpus), decoders, "{cpus} CPUs");
        }
    }

    /// Decodes run off the calling thread, at most `limit` at once, and a
    /// panic in one reaches the caller.
    #[test]
    fn decoder_runs_at_most_limit_decodes_at_once() {
        let caller = std::thread::current().id();
        let running = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        crate::runtime::handle().block_on(async {
            let decoder = Decoder::with_limit(2);
            run_chunk_tasks(
                0..12_u32,
                12,
                |_, _: Parts<()>| {
                    let (decoder, running, peak) = (decoder.clone(), running.clone(), peak.clone());
                    async move {
                        decoder
                            .decode(move || {
                                assert_ne!(std::thread::current().id(), caller);
                                let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                                peak.fetch_max(now, Ordering::SeqCst);
                                std::thread::sleep(std::time::Duration::from_millis(5));
                                running.fetch_sub(1, Ordering::SeqCst);
                                Ok(())
                            })
                            .await
                    }
                },
                |()| Ok(()),
            )
            .await
            .expect("all decode");
        });
        assert!(peak.load(Ordering::SeqCst) <= 2);

        let result = std::panic::catch_unwind(|| {
            crate::runtime::handle().block_on(async {
                Decoder::with_limit(1)
                    .decode(|| -> Result<(), ArrayError> { panic!("decode panicked") })
                    .await
            })
        });
        let payload = result.expect_err("the panic propagates");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"decode panicked"));
    }

    /// `run` runs its work on a decode thread and returns its value; a panic
    /// comes back as a `JoinError`, for the caller to report.
    #[test]
    fn run_returns_the_value_or_the_panic() {
        let caller = std::thread::current().id();
        crate::runtime::handle().block_on(async {
            let decoder = Decoder::with_limit(1);
            let name = decoder
                .run(move || {
                    assert_ne!(std::thread::current().id(), caller);
                    std::thread::current().name().map(str::to_owned)
                })
                .await
                .expect("the work returns");
            assert_eq!(name.as_deref(), Some("rustytree-decode"));
            let err = decoder
                .run(|| -> u8 { panic!("build panicked") })
                .await
                .expect_err("the work panics");
            assert!(err.is_panic());
        });
    }

    /// Writes through `cells` from several tasks land in the `Vec`.
    #[test]
    fn output_bytes_round_trip() {
        let output = OutputBytes::zeroed(6);
        // SAFETY: the two ranges are disjoint.
        unsafe {
            output.cells().index_mut(0..2).copy_from_slice(&[1, 2]);
            output.cells().index_mut(4..6).copy_from_slice(&[5, 6]);
        }
        assert_eq!(output.into_vec(), vec![1, 2, 0, 0, 5, 6]);
        // Dropped without `into_vec`: freed by `Drop`.
        drop(OutputBytes::zeroed(1 << 20));
    }
}
