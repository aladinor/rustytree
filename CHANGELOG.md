# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Until the first tagged release, every PR appends to `[Unreleased]`. On
release, that section is renamed to `[x.y.z] - YYYY-MM-DD` and a fresh
`[Unreleased]` block is started.

## [Unreleased]

### Added

- An icechunk repository on S3 opens from its URL, with no session and no
  import of the Icechunk Python package ([#293], #289):
  `xr.open_datatree("s3://bucket/prefix", engine="rustytree", branch="main",
  storage_options={"region": "us-east-1", "anon": True})`. rustytree opens it
  with icechunk's own `Repository::open` and `readonly_session`, so a first
  open uses one client and downloads the snapshot once, where a session open
  uses two and downloads it twice (once in the Python package's preload). It
  works with `xr.open_datatree`, `xr.open_groups` and `xr.open_dataset`, with
  and without `group=`, and returns the tree a session open of the same
  snapshot returns. The repository file `repo` is still read twice.
  - New keywords `tag` and `snapshot_id`, beside `branch`: at most one of the
    three, also for a local repository path. Two together, or `tag` or
    `snapshot_id` with a session or a plain local store, raise `ValueError`.
    On an `s3://` URL a repository, branch, tag or snapshot that is not there
    raises `KeyError`, and on a local path too (see Changed, #297).
  - Nothing is detected (the detection removed in [#16] is not back): the URL
    is an icechunk repository when one of the three keywords is given, and a
    plain Zarr store otherwise, with the requests it sent before.
  - `storage_options` takes the keys of a plain `s3://` store. With an
    `endpoint` option, requests use path-style addressing. Without keys and
    without `anon`, credentials come from the AWS SDK's default chain
    (icechunk's `from_env`), which also reads `AWS_PROFILE` and the `~/.aws`
    files; a plain store reads neither. Without an `endpoint` option, give
    `region` (or set `AWS_REGION`): the AWS SDK needs one and has no
    default, so without it the open fails off AWS, with an error that says
    so.
  - With `chunks=`, two opens of the same URL and `branch=` before and after
    a commit get the same dask names (xarray names them from the URL and the
    keywords), so one graph holding both returns one version for both. Pass
    `snapshot_id=` to compare versions. Documented with a warning.
  - With environment credentials each URL open resolves the environment
    again, and its session replaces the one cached under the same bytes.
  - Lazy arrays pickle (for `dask.distributed`) with anonymous or environment
    credentials, through icechunk's own session bytes. With `access_key_id`
    and `secret_access_key` in `storage_options` the open and the reads work,
    but pickling a lazy array raises `ValueError`: rustytree writes no secret
    into a pickle. (A session built with static keys still pickles them, as
    icechunk does; that is unchanged.)
  - Virtual chunks, refreshable credentials and a repository configuration of
    your own still need a session.
- Docs: `docs/` now builds as a website with Sphinx, with an API page that
  lists every keyword of the three open functions ([#256], #250). The build
  command is in `docs/contributing.md`, and CI runs it with warnings as
  errors. Read the Docs will host it (`.readthedocs.yaml`), once the project
  is set up there: the steps are in `docs/release-process.md`.
- Docs: the site has a favicon, an "Edit on GitHub" link on each page and a
  copy button on code blocks (new docs dependency: `sphinx-copybutton`).
  Names from xarray, icechunk and Python on the API page link to their
  documentation, and that page has an example and more links from its keyword
  table to the user guide ([#279], #270).
- Docs: the start page has cards that link to the main sections, and the
  install commands (pip or uv) and the plain Zarr store variants (local path,
  `s3://`, `file://`) are in tabs (new docs dependency: `sphinx-design`). The
  old anchors still work ([#280], #271).
- Docs: a short note in *Tuning and debugging* on the first open of a process
  where other xarray engine plugins are installed: passing
  `RustytreeBackendEntrypoint` as `engine` skips their imports ([#291], #290).
  No code change.
- Reviews: every launch of the multi-agent PR review now leaves a record in the
  review-metrics format shared with other projects ([#287], #286).
  `tools/review/launch.py` writes a start marker, refuses a launch when the
  reviewed copy is not at the expected commit, and records the result, also of
  a launch that failed or was killed. A corrected record cancels the rows it
  replaces. It calls the shared writer from a checkout of the AtmoScale Handbook
  and uploads nothing unless asked. The review
  workflow also returns the severity a finder first gave (`raised_severity`) and
  the finder's name, can review a whole PR again in a later round
  (`scope: "full"`, which needs the PR's whole file list), and has a `replay` argument that tells reviewers to read no
  PR page and no later commit.

### Changed

- A missing icechunk repository, branch, tag or snapshot on a local path
  raises `KeyError`, with the message an `s3://` URL gives ([#299], #297).
  Code that catches the old error must now catch `KeyError`:
  - a branch, tag or snapshot the repository does not have raised
    `RuntimeError`;
  - a path that does not exist raised `OSError` with `branch=` and
    `ValueError` with `tag=` or `snapshot_id=`. Without these keywords it is
    still `OSError`.

  Other failures (permission, a corrupt repository, `tag=` on a directory
  that is not a repository) keep their type.
- The "Lazy reads and indexes" page (`docs/usage/lazy.md`) has shorter sentences and
  paragraphs, lists for its enumerations, and no issue numbers ([#298], #272).

- `branch=` on an `s3://` URL now opens the URL as an icechunk repository at
  that branch ([#293], #289). It was silently ignored there, and the URL read
  as a plain Zarr store. An open of a plain `s3://` store that passes
  `branch=` now raises `KeyError: no icechunk repository at s3://...`: drop
  the keyword. An open of an `s3://` URL without `branch=`, `tag=` or
  `snapshot_id=` is unchanged, except that the `KeyError` for a missing
  `zarr.json` now ends with a hint at these keywords.
- A string or path input no longer imports the Icechunk Python package
  ([#293], #289); only a session does, and that process has imported it
  already.
- The `ValueError` for a `storage_options` value that is not a boolean no
  longer quotes the value ([#293], #289).
- The links in the README, the docs, the package metadata, the xarray engine
  entry (`url`) and this file point to `AtmoScale/rustytree`, where the
  repository now lives ([#296]). GitHub redirects the old `aladinor/rustytree`
  addresses. No behavior change.
- Bump the locked `zarrs` from 0.23.14 to 0.23.15 and `zarrs_storage` from
  0.4.5 to 0.4.6, with the crates that move with them ([#281]):
  `zarrs_chunk_grid`, `zarrs_chunk_key_encoding`, `zarrs_codec`,
  `zarrs_data_type`, `zarrs_filesystem`, `zarrs_metadata`,
  `zarrs_metadata_ext`, `zarrs_plugin` and `blusc`, and the new `zrip`,
  `zrip-core`, `zrip-decode`, `zrip-encode` and `fearless_simd`.
  `Cargo.toml` asks for `zarrs` 0.23.15 at least, since that version checks a
  shard index for an entry whose end wraps `u64` where earlier ones panicked;
  rustytree's own check before every whole decode of a shard (#210, [#222])
  is removed, so a shard decoded whole has its index decoded once instead of
  twice. A read of such a shard still fails with `ValueError`; for such an
  entry zarrs's message is now
  `the shard index references overflowing or out-of-bounds bytes`. zarrs
  0.23.15 also refuses that index for a read that touches only other inner
  chunks of the shard; rustytree decodes the index of a partial read itself,
  so that read still succeeds, as with `engine="zarr"`. The requests of a
  read are unchanged, and no measured read is slower beyond the spread of its
  runs, except of arrays with the `numcodecs.fixedscaleoffset` filter (see
  Fixed below). Partial reads of 16 MiB `zstd` shards of 256 KiB inner chunks
  peak about 0.7 to 1.8 MiB higher, on peaks of 22 to 29 MiB (medians of 6 to
  20 fresh processes, release builds, local disk, `RAYON_NUM_THREADS=4`; most
  ranges overlap). With 1 KiB inner chunks, or `zstd` shards of shards, the
  median went down.

- Arrays with a `transpose` codec read several times faster, and for 1, 2 and
  4-byte dtypes with the transpose in the inner chunks about as fast as
  without it ([#292], #288). `float64` stays about 5 ms a sweep slower, and so
  does a transpose around the shards (8.0 against 3.5 ms for `float32`).
  rustytree now decodes that codec itself for dtypes of a fixed size, with a
  copy of whole elements in tiles; zarrs copies element by element, and still
  does the rest (encoding, `string` arrays). One sweep of 720 x 1832 read from
  a shard takes 2.9 ms instead of 36.1 for `uint8`, 3.8 instead of 44.0 for
  `uint16`, 7.0 instead of 45.6 for `float32` and 13.8 instead of 58.5 for
  `float64`, against 3.2, 3.8, 5.9 and 8.9 ms without the codec; one element of
  it takes 2.7 ms instead of 36.8 for `uint8` (medians of 20 fresh processes,
  release builds, 12-thread laptop, local disk, blosc zstd,
  `RAYON_NUM_THREADS=4`). Peak memory and reads of other arrays are unchanged.

- Docs: the Errors page is laid out by exception type, the Performance page
  starts with the KLOT table, and session cache, timing and logging are on a new
  "Tuning and debugging" page. The measurements of the Dask and Lazy reads pages
  are in a "Measurements" section of each ([#283], #269).
- Docs: the usage pages for groups, consolidated metadata, CF times, lazy reads
  and Dask each start with a short answer and a snippet, followed by the existing
  text with rare cases later and the warnings set apart ([#282], #268).
- When the bytes of an icechunk session cannot be read, the `ValueError` now
  names the versions of rustytree, of the icechunk crate it links and of the
  Python icechunk installed, and says that a version mismatch is the likely
  cause, instead of only `wrong msgpack marker FixArray(2)` or the like
  ([#262], #259). The same holds where a pickled array is reopened, as on a
  Dask worker. The text of icechunk's own error is the `__cause__`. The crate
  version is also in `rustytree._rustytree.ICECHUNK_VERSION`.
- Docs: the site's `usage.md` page is now a "User guide" index, one line per
  task with a link, and the links to its old section headings still work. The
  start page has an install line, the other ways to open a store and a short
  list of common tasks, and says when `stable` starts to exist. The top menu
  is Getting started, User guide, Performance and API; the changelog moved
  under "More" ([#276], #266). The install commands there, in Getting
  started and in the README also show `uv` ([#276], #266).
- Docs: Getting started is now one runnable story (install, open the public
  KLOT store, its output, one group, one selection), followed by one block per
  input. Snippets use `tree` for the tree and say where `session` comes from
  ([#278], #267).
- CI: Dependabot puts the `zarrs*` crates in their own PR, as the `zarrs` group
  in `.github/dependabot.yml` intended, and no longer in the general
  `cargo-minor` PR ([#275]). `pyo3` and `numpy`, which could land there too,
  now stay in the `pyo3` group.
- CI: every GitHub Action in the workflows is pinned to a full commit SHA,
  with its tag in a comment that Dependabot keeps updated ([#261], #186). A
  tag or branch moved upstream no longer changes what CI and the release
  workflow run. No action changes its major version, and the wheels build
  with the same Rust toolchain.
- Docs: `docs/usage.md` is split into pages of the documentation site:
  Getting started, Usage (six pages) and Performance, which takes the KLOT
  table from `docs/architecture.md` ([#260], #251). `docs/usage.md` stays as a
  short page that links to them. Most of the history of older versions that
  this file already records is gone from the user pages. The README links point to the
  site, and `pyproject.toml` has its `Documentation` URL; PyPI shows both
  after the next release.
- `REVIEW.md` and the review workflow name `src/positions.rs` with the other
  read-path files ([#257], #216): a change to it is reviewed at the deep tier,
  and a person must approve it.
- A read by a boolean mask or an uneven list of positions holds its copy of
  the positions in 2 bytes each instead of 8 ([#255], #216). A read by a
  mask of half of 4,000,000 `int8` grows peak memory by 14 to 18 MiB
  instead of 26 to 30. No measured read is slower beyond the spread of its
  runs (the ranges of five runs overlap `main`'s or are better); one, a half
  mask of `float64` on an unsharded icechunk store, may be about 1% slower.
  One column of a mask of the rows of a tall `int8` array reads up to nearly
  three times faster. Values are unchanged. Figures are from release builds;
  the measurements are in `docs/architecture.md`, under the memory of a read
  of positions.
- The fork warning in `docs/usage.md` and in `src/runtime.rs` now says that no
  read is safe in a process forked after an open ([#253], #244). Forked right
  after the open, every read tried hung on a local store, a read of one chunk
  included; a few small reads returned when forked 15 s later. It said only
  that a read of more than one chunk hangs. Fork after an open stays
  unsupported; no code changed.
- Docs: the README is rewritten for new users: what rustytree is, install, an
  example, and when to use `engine="zarr"` instead ([#254], #248). Its links
  and images are absolute, so they work on PyPI. The source build moves from
  the README and `docs/usage.md` to `docs/contributing.md`. `docs/usage.md`
  now lists the data types that rustytree reads.
- Reviews: `REVIEW.md` holds the steps of a launch, the rules for the machine
  that were pasted into each launch by hand, the `Follows #<pr>` line of
  follow-ups, and the question which PR let a bug in ([#287], #286).
  `src/fixed_scale_offset.rs` is now reviewed as read-path code, on the deep
  tier.

### Fixed

- An array whose `numcodecs.fixedscaleoffset` filter names its types, such as
  `float32` or `int16`, opens ([#304], #302). zarr-python writes the name for a
  filter made without `dtype`, and writes `astype` as it was given. rustytree
  knew only type strings such as `<f4`, so the array, and with it the whole
  group, failed to open with `fixedscaleoffset cannot interpret Zarr V2 data
  type as V3 equivalent`. The names and one-letter codes that `numpy.dtype`
  accepts for the supported types now read as with `engine="zarr"`, except
  `long` and `ulong`, whose size depends on the platform, and a letter with a
  byte order (`>h`): these still fail to open. A filter that names a type it
  does not support here (`float16`, `bool`, `complex64`, `complex128`) no
  longer keeps the group from opening: only a read of that array fails, as it
  did with the type string.
- A float array whose `numcodecs.fixedscaleoffset` filter comes before a
  sharding codec reads the values `engine="zarr"` reads ([#300], #284). An
  inner chunk that zarr-python left out, because its stored values equal the
  fill value, read as the fill value: wrong numbers without an error.
  rustytree now decodes the filter for float dtypes itself, as it did for
  integer ones, and does not apply it to the fill value. This is for one
  filter; a chain of several before a sharding codec is not covered, see #301.
  Reads of float arrays with this filter, which `zarrs` 0.23.15 had made
  slower, are again as fast as with 0.23.14 ([#300], #285). Of a `float32`
  array stored as `int16`, one uncompressed chunk of 256 x 256 takes 0.14 ms
  instead of 0.24 (0.14 with 0.23.14), a stepped read 7.7 ms instead of 12.8
  (8.0), and the whole array of 4 x 2048 x 2048 19.7 ms instead of 23.6
  (21.9). Medians of 20 fresh processes per build, each the median of 9 reads;
  release builds, local disk, warm page cache, `RAYON_NUM_THREADS=4`, Intel
  i7-9750H.
- An array with the `numcodecs.fixedscaleoffset` filter reads the values
  `engine="zarr"` reads, with the exception below ([#281]). The offset
  and scale were held as 32-bit floats, so a `float64` array with an offset of
  273.15 read 280.1299939 for 280.13, and an `int32` one could read one off. A
  filter stored as a one-byte type (`|u1`), which failed to open, now opens.
  zarrs 0.23.15 fixes both, but rounds the decoded value of an integer dtype,
  where numcodecs truncates it, so rustytree now decodes integer dtypes
  itself. For them it also mirrors zarr-python where the filter comes before a
  sharding codec: an inner chunk that zarr-python left out because its stored
  values equal the fill value read as the fill value, and now reads as
  written. The exception, beside a chain of these filters (#301): a value past
  the upper end of a `uint32` (or below -2^31) reads as its low 32 bits, where
  NumPy mostly gives 0 (or 2^31).
  Some reads of integer arrays with this filter take longer than before. Of an
  integer array stored in its own dtype, the filter's default, the most is a
  read of one uncompressed chunk of 2048 x 4096: `int16` 14.6 to 17.8 ms (1.22
  times; it is now computed in `float64`, as numcodecs does, where it was
  `float32`), `int32` 30.5 to 32.7 ms (1.07 times) and `int64` 47.2 to 52.9 ms
  (1.12 times). Measured again for [#300], `int16` still takes 1.24 times as
  long, and `int32` and `int64` no longer do. Medians of 20 fresh processes per
  build, each the median of 9 reads; release builds, local disk, warm page
  cache, `RAYON_NUM_THREADS=4`, Intel i7-9750H.
- The error for an icechunk session that cannot be read no longer shows what
  it quotes from the session, which could be a credential ([#262], #259). It
  is cut at its first quote and ends with `<redacted>`. Only a message that
  serde itself builds (`unknown variant`, `unknown field`, `invalid type`,
  `invalid value`) keeps its text after the value, and shows the value when
  it is exactly one of the type names icechunk uses for the credentials and
  the storage of a session, such as `s3_requester_pays`. A value that an
  error held outside quotes would still be shown; none is known. No released
  pair of icechunk versions is known to have put a credential in an error.
- Docs: wrong statements in the README and `docs/` ([#252], #246). The
  install instructions now say that icechunk is installed separately, the
  glob keyword is `group_filter=`, the `storage_options` keys and the URL
  schemes of plain stores are listed, and the demo notebook command,
  the module map and the KLOT `chunks` warning are corrected or added.

## [0.8.0] - 2026-12-23

A minor release. These changes can affect existing code; each is described
in full in its entry below:

- A plain Zarr v3 store with consolidated metadata opens from that metadata
  alone, as with `engine="zarr"` ([#207]): a map older than the store now
  opens as it was written; `consolidated=False` reads the store instead. A
  `group=` open reads and parses the root's whole `zarr.json`. Some `group=`
  opens that succeeded on 0.7.0 now raise: a group added after consolidation
  raises `KeyError` (pass `consolidated=False` to read the store), and in
  `open_dataset`, `open_groups` or
  `open_datatree(include_ancestor_coords=False)`, an error reading the root's
  `zarr.json` such as a server error after retries or an HTTP 400 raises
  `RuntimeError`, also on a store without consolidated metadata
  (`consolidated=False` leaves that read out).
- A `group=` that names a Zarr v3 array, or a store whose root is one,
  raises `ValueError` ([#239]); it raised `RuntimeError` or `KeyError`.
- A literal `group=` open leaves out ancestor variables that do not fit the
  group's root, and keeps a closer ancestor's coordinate or data variable
  status where two ancestors disagree ([#189], [#195]).
- A chunk grid zarrs would list more than 33,554,432 (2**25) chunks of, in
  one array ([#224]) or in all the arrays of one open together ([#240]),
  raises `ValueError`.
- A `rectilinear` chunk grid is reported as `engine="zarr"` reports it
  ([#213]): `chunks={}` gives one dask chunk per stored chunk, and where a
  dimension's chunks are not regular in effect, `encoding["chunks"]` holds a
  tuple of their sizes and `to_zarr` raises xarray's `TypeError` instead of
  writing a regular grid.

### Changed

- A tag run of the release workflow now fails before it builds anything
  when the tag is not `v` plus the version in `Cargo.toml` ([#241], #197).
  Before, a tag on the wrong commit, or with a typo, published whatever
  version that commit's `Cargo.toml` had. A pre-release tag may be written
  in semver or in PEP 440 form (`v0.8.0-rc.1`, `v0.8.0rc1`). The run also
  fails when `pyproject.toml` has a static `version`, which maturin would
  build instead of `Cargo.toml`'s. The check is
  `tools/check_release_tag.py`, which can also be run before pushing a tag.
- The release workflow's build jobs no longer hold a token that can write
  to the repository or request an OIDC token ([#241], #186). The default is
  now `contents: read`; only the `release` job has `contents: write`, and
  only `pypi-publish` has `id-token: write`.
- The arrays of one open now share a budget of 33,554,432 (2**25) listed
  chunks ([#240], #226). zarrs lists every chunk a `rectilinear` (or zarrs's
  `rectangular`) axis given by edges declares, and only each array's own
  count was bounded (2**25, #219, which stays): a store of several such
  arrays could still exhaust memory at open, with no Python error. The array
  that would take the total over the budget is refused with `ValueError`
  before zarrs lists its chunks, naming the array, its count, the total and
  the budget, on plain, consolidated and icechunk stores. Arrays on
  `regular` grids count nothing. Every array the open builds counts, those
  named in `drop_variables` and those of groups `group_filter` drops after
  the walk included: any group, for a relative pattern or one with `?` or
  `[`; for an absolute pattern whose only wildcard is `*`, a group whose
  path could lead to a match, such as a `/h` that has no `x` under `/*/x`.
  A store refused whole opens group by group with `group=` only if its large
  arrays are in different groups, and with `include_ancestor_coords=False` if
  one is in an ancestor of the group; arrays of one group that are over the
  budget together are refused however they are opened. Without the budget,
  `open_datatree` of two arrays of 2**25 chunks whose sizes are not regular
  in effect grew peak RSS by 4.3 GiB, and of one by 2.3 GiB; of two that are
  regular in effect, by 1.3 GiB (three fresh processes each, release build
  `.so` md5 `01a6e0d7d07872bc82386d2aa9035ff9`, 12-thread Intel i7-9750H,
  local disk).
- `docs/usage.md` now says how a full-tree open of a store without
  consolidated metadata treats a node whose name holds a backslash, where
  `engine="zarr"` leaves the node out or raises `KeyError`, and that writing
  such a tree back with `to_zarr` is not safe ([#238], #183). A test pins
  both engines. No behaviour change.
- The last three figures of the #188 review ([#237], #188): in
  `docs/architecture.md`, the KLOT glob speed-up ratio of the #25 bullet
  (*Performance*), whose build was not named, is gone, and the 3 to 6
  percent that decode plans cost an open where they save nothing (*Decode
  plans*) now says its build was not recorded; `docs/contributing.md`
  (*Measurements*) now exempts rough network-bound expectations, such as the
  README's for an open of KLOT, from naming a build or machine. Docs only.
- A `group=` that names a Zarr v3 array now raises
  `ValueError: group '/a/v' is an array, not a group` from `open_datatree`,
  `open_groups` and `open_dataset` on local, `s3://` and icechunk stores,
  and so does opening a store whose root is one
  (`group '/' is an array, not a group`), with or without `group_filter=`
  ([#239], #191). **The exception type changes**: code that catches the old
  one for this case must catch `ValueError`, the base class of zarr-python's
  `ContainsArrayError`. Before, a plain store raised
  `RuntimeError: failed to open group /a/v ...: error parsing metadata ...`
  from all three; an icechunk store raised `RuntimeError` from
  `open_datatree` and `open_groups` and `KeyError` (`not found in store`)
  from `open_dataset`; an icechunk store whose root is an array raised
  `RuntimeError: icechunk: arrays under / have no parent group` from all
  three. On a plain store such an open sends one more request than before
  (the array's `zarr.json` is read again, to tell it from an invalid one);
  no other open does, except one that fails on a `zarr.json` that does not
  parse as a group's. A missing `group=` stays a `KeyError`, and so does a
  Zarr v2 array, named by `group=` or at the root. On a plain store the same
  `ValueError`, naming the array, replaces that `RuntimeError` for any other
  group an open reads that is a Zarr v3 array: one that a group's own
  out-of-date consolidated metadata names as a group (`/g/h` in `/g`'s), from
  `open_datatree` and `open_groups` of a group above `/g`; and an array `/v`
  with a group stored below it, from `open_datatree(group="/v/x")`, which
  reads the ancestors. `open_dataset` of `/`, `/g` or `/v/x` and
  `open_groups(group="/v/x")` open as before.
- `docs/architecture.md` (*Concurrency*) no longer gives the timing of a
  small read delayed by decoding on the main runtime's workers, whose build
  was not recorded and whose measurement variant was never committed, nor
  the sentence and comparison that rested on it ([#236], #188). Docs only.
- A selection by a list of positions (`isel(t=[0, 63])`, a boolean mask,
  `.sel` with a list of labels) now reads only the chunks, and of a sharded
  array only the inner chunks, that hold a selected position, as
  zarr-python does ([#185], #162). The backend array declared
  `IndexingSupport.BASIC`, so xarray read the list as the slice from its
  first to its last position and picked the positions in memory: every
  chunk between them was fetched and the whole covering range allocated.
  It now declares `IndexingSupport.OUTER`: `_raw_indexing_method` checks
  an integer-array key as NumPy does (`IndexError` outside the axis,
  negative positions from the end), reads its distinct positions in
  ascending order, evenly spaced ones as a stepped range and any others
  through the new keyword-only `positions=` of `ZarrsArrayHandle.read_subset`
  (one contiguous `uint64` NumPy array per dimension, copied once, with no
  Python object per position; an `AxisSelection::Positions` in Rust, read by
  the stepped path of #118), and restores the key's order and repeats.
  Lists on several dimensions select every combination of their positions
  (outer indexing), as with `engine="zarr"`. Values are unchanged.
  Measured on release builds (`maturin build --release` of this change and
  of the commit before it) on a 12-thread Intel i7-9750H laptop, from a
  local-disk store, each figure the range over three runs of the median of
  7 warm reads in a fresh process, peak memory the growth of peak RSS over
  the first read; requests over the S3 stand-in of the test suite. Three
  scans of 1,000 (128 x 128 float32, one per chunk) went from 1,000 chunk
  requests (60.6 MB) to 3 (182 KB, zarr-python's count) unsharded, and from
  10 whole shards (60.6 MB) to 6 requests (187 KB) sharded, with read time
  from 22-25 ms to under 1 ms and peak memory from 74-117 MB to 2-3 MB;
  two of four 1 MiB inner chunks of one shard went from the whole shard
  (4.3 MB) to the index and two ranges (2.2 MB). These gains are for lists
  that leave chunks out. A dense list that touches every chunk of its range
  reads the same chunks as before: over the positions of a boolean mask of
  half of 2,000,000 int8 in chunks of 100,000, in 6.4-6.8 ms against
  6.1-6.2 ms and 8 MB against 6-8 MB of peak memory; over half the rows of
  a 2000 x 1000 float32 array, in 3.1-3.4 ms against 3.8-4.3 ms and 12 MB
  against 19-20 MB (about 60%). A pointwise
  (vectorized) selection read the outer selection of the distinct
  positions it names along each dimension instead of their covering range;
  it now reads only the chunks holding a point (next entry). Reads by slice,
  stepped slice and integer, and dask reads, send the same requests as
  before.
- A pointwise (vectorized) selection, such as `isel` or `.sel(...,
  method="nearest")` with `DataArray` indexers along a shared new
  dimension, indexers of two or more dimensions, or the positions of a 2-D
  mask (`np.nonzero`), now reads only the chunks, and of a sharded array
  only the inner chunks, that hold a point, as zarr-python's `vindex` does,
  and allocates an output of the points alone ([#202], #176). Since [#185] xarray read
  such a key as the outer selection of the positions it names along each
  dimension (every combination of them) and picked the points from it in
  memory. `RustyBackendArray.__getitem__` now reads a `VectorizedIndexer`
  itself: indexers that vary along a common dimension are passed as points
  through the new keyword-only `points=` of `ZarrsArrayHandle.read_subset`
  (one contiguous `uint64` NumPy array per point dimension, copied once,
  with no Python object per point). Rust sorts the points by chunk and
  fetches each chunk holding one once, and of a shard the index and the
  inner chunks holding one, coalesced as before, or the shard whole when
  every inner chunk holds one. An indexer that varies along dimensions of
  its own is read as a list of positions along its axis, as before. Values,
  dtypes and dimension order are unchanged (checked against
  `engine="zarr"` and NumPy's `vindex`, with unsorted and repeated points,
  negative and non-`int64` positions, booleans, big-endian, fixed-width and
  variable-length strings, unwritten chunks and inner chunks); a point
  outside the array raises `IndexError`, as before. Basic and outer keys
  (slices, stepped slices, lists, 1-D masks) take the same path as before
  and send the same requests; a `chunks=` open reads each dask block with a
  basic key, as before.
  The requests now equal zarr-python's in every case measured (on the
  plain Zarr stores; those of icechunk were not counted).
  Measured on release builds (`maturin develop --release` of this change,
  and a `maturin build --release` wheel of the commit before it, each with
  its own target directory) on a 12-thread Intel i7-9750H laptop, from
  local-disk stores, plain Zarr and icechunk: each time the range over
  three runs of the median of 7 warm reads in a fresh process, peak memory
  the growth of peak RSS over the first read; requests over the S3
  stand-in of the test suite (zarr-python's at its local store's `_get`).
  On a 2000 x 2000 float32 array in 100 x 100 chunks, 100 random points
  went from 400 chunk requests (9.0 MB) to 87 (2.0 MB), 7.9-8.4 ms to
  2.2-2.4 ms and 6.7-6.9 MB to 4.8-5.0 MB of peak memory; 10,000 points on
  the diagonal from 400 requests to 20 (0.45 MB), 8.9-9.2 ms to 1.5-4.1 ms
  and 20.4-20.6 MB to 3.0-3.8 MB. From an icechunk repository, 100
  diagonal points went from 32.9-35.0 ms to 2.4-2.8 ms. On a 64 x 512 x
  512 float32 array in 32 x 256 x 256 shards of 8 x 128 x 128 chunks, 100
  diagonal points went from 8 whole shards (31.2 MB) to 10 requests
  (2.7 MB), 32-35 ms to 2.9-3.2 ms and 83 MB to 6-10 MB; 10,000 points on
  two dimensions with a 256-long slice on the third read the same 4 shards
  in 63-67 ms instead of 390-398 ms, at 127-138 MB of peak memory instead of
  259 MB (`engine="zarr"`: 385-396 ms, 445-447 MB; much of it is xarray's
  own key, three `int64` arrays of the result's shape). Points that touch
  every chunk read the same chunks as before, in no more time and with less
  memory: 10,000 random points on the 2000 x 2000 array in 8.4-8.6 ms
  against 10.8-11.1 ms, at 7.2-7.7 MB against 22-23 MB; on the sharded 3-D
  array, in 32.6-33.6 ms against 31.7-33.5 ms, at 83 MB against 86 MB. Of a sharded array, points
  spread over many inner chunks now make more, smaller requests than the
  whole shards read before, as zarr-python does: 100 random points on the
  2000 x 2000 array in 500 x 500 shards from 16 requests (9.0 MB) to 32
  (7.0 MB), still in 2.3-2.5 ms against 7.5-8.8 ms; 100 random points on
  the 3-D array from 8 requests (31.2 MB) to 18 (26.8 MB). 10,000 random
  points on the 3-D array peak above `engine="zarr"`: at 27-31 MB unsharded,
  down from 87-89 MB, against 15-18 MB; at 82.6-82.7 MB sharded, where every
  shard is read whole, down from 86 MB, against 68-71 MB. Slices, stepped slices, outer lists
  and 1-D masks send the same requests as before, with times and peak
  memory within the run-to-run spread.
- A literal `group=` open (`include_ancestor_coords=True`, the default)
  merges the ancestors' variables onto its root as before, except in these
  cases, where 0.7.0 also raised xarray's `UserWarning` "unable to
  unambiguously determine if these variables should be coordinates or not",
  which is no longer raised ([#189], [#195], #182):
  - A data variable named like a dimension it is not on, beside a variable
    on that dimension, was ambiguous to xarray's merge (the `UserWarning`);
    when the merged root also had an indexed coordinate, it came out a
    coordinate on lazy opens and on default opens with
    `create_default_indexes=True`, and a data variable on default opens with
    `create_default_indexes=False`. The ancestor variable that caused it is
    now left out, and the variable is a data variable on every open. For
    example, with `t` on `k` a data variable of the group and
    `on_t` on `t` a data variable of its parent, `on_t` is left out and `t`
    is a data variable, as with `engine="zarr"`; with `t` on `x` a data
    variable of the group, `q` on `t` in its parent and another `q` in the
    root, the merged root has no `q` (0.7.0 gave the parent's).
  - A name held by two ancestors with different status now keeps the closer
    one's status (0.7.0 made it a data variable). For example, a
    coordinate `s` in the parent and a data variable `s` in the root give
    the parent's coordinate `s`.

  A variable is judged against the variables kept so far: the group's own,
  then those of closer ancestors. Each name is taken from the nearest group
  that holds it, even when that group's variable is left out. Layouts
  without such a clash open as on 0.7.0, a non-index coordinate named like
  a dimension included.
- A read of exactly one whole chunk, or one whole shard, of an integer or
  float dtype (`int8` to `int64`, `uint8` to `uint64`, `float32`,
  `float64`; CF-encoded times and durations stored as integers included) no
  longer copies the decoded chunk ([#192], #179). It went through zarrs's
  own read, which decodes the chunk and then converts the decoded bytes
  into a typed `Vec`, a second buffer the size of the result; now the
  buffer the codecs decode into is handed to NumPy as it is, as a read of
  several whole chunks already was. The request is the same (one per
  chunk), the decode still runs on the calling thread, and values are
  unchanged. `bool` and strings, fixed-width (`<U`) or variable-length,
  keep their conversion, as on 0.7.0. Measured on release builds of this
  change and of the commit before it on a 12-thread Intel i7-9750H laptop
  shared with other jobs (load average 5 to 6), from a local-disk plain
  store, each figure the range over three runs of the median of 15 reads,
  each read after a fresh open in one process: one 32 MiB zstd-compressed
  `float32` chunk 63.5-63.9 ms to 49.3-51.4 ms (zarr-python 54.4-60.7),
  uncompressed 27.1-30.3 to 14.5-15.2 (19.2-26.9); one 16 MiB shard of 64
  inner chunks 9.7-12.6 to 4.2-5.4 (16.3-20.7); one 32 MiB shard
  33.0-36.2 to 20.4-21.7 (31.7-48.9). That is still slower than reading
  63 of its 64 inner chunks by range, a path this change leaves alone
  (13.0-16.8 ms before, 13.5-16.2 after, the same within run-to-run
  spread), partly because glibc maps the whole-shard read's two 32 MiB
  buffers (the shard as fetched and the result) afresh on every read. Peak
  memory, the growth of peak RSS over one read in a fresh process, for one
  32 MiB chunk of compressible `float32`, or one shard of it in 256 KiB
  inner chunks: 64.0-67.7 MiB to 36.9-40.6 MiB on the plain store, 68.8-73.2
  to 41.7-45.8 on a local icechunk repository. A partial read that covers
  a whole shard is unchanged.
- The version is written in one place, `Cargo.toml` ([#198], #187).
  `pyproject.toml` declares `dynamic = ["version"]`, so maturin copies the
  crate's version into the wheel and sdist metadata, and
  `rustytree.__version__` is now read from the installed package's metadata
  (`importlib.metadata.version("rustytree-xarray")`) instead of a literal.
  Imported from a source tree that is not installed, it is `"0+unknown"`
  rather than an error. The values of installed builds are unchanged. For
  the release process, a bump is `Cargo.toml` and its `Cargo.lock` entry
  (`cargo update --workspace --offline`); `pyproject.toml`, `__init__.py`
  and the test no longer hold the version, and
  `tests/test_phase1_scaffold.py` now checks the installed metadata against
  `Cargo.toml`, so a CI build whose metadata disagrees with the crate fails
  the test. The release wheels and sdist are checked by the dry run that
  `docs/release-process.md` describes, not by a test.
- A tree open of a plain Zarr v3 store reads each node's `zarr.json` once
  and lists each group once ([#201], #177). The walk listed every group
  twice (to find the groups, then to open each) and opened every node
  again: without consolidated metadata each array's `zarr.json` was read
  three times and each group's four (the root's twice), against twice and
  three times for zarr-python. It now builds each child group and array
  from the metadata its parent's listing read, checked as zarrs's own open
  checks it, so errors are unchanged (153 broken-store opens gave the same
  error or tree before and after). A node named by consolidated metadata
  is still read from its own `zarr.json`, once. On the S3 stand-in of the
  test suite, an open of 10 groups of 3 arrays sends 52 requests instead of
  154 (zarr-python reads 92 `zarr.json`), one of 291 nodes 371 instead of
  1,109; with consolidated metadata 51 instead of 132 and 370 instead of
  1,091 (zarr-python reads 1, #199). `open_dataset(group=)` reads each array
  once instead of twice. A `group=` tree open that adds its ancestors'
  variables reads each `zarr.json` once since [#214]. Measured
  on release builds (`maturin build --release` of the commit before,
  `maturin develop --release` of this change) on a 12-thread Intel i7-9750H laptop, the median of 9
  fresh processes of the second open in each, before and after
  alternated: on local disk 10.2 to 8.3 ms (41 nodes) and 68.0 to 58.0 ms
  (291 nodes); on the S3 stand-in with 5 ms added to each request 186 to
  108 ms and 367 to 275 ms.
- **A plain Zarr v3 store with consolidated metadata opens from that
  metadata alone, as with `engine="zarr"`, and a map older than the store
  now opens as it was written** ([#207], #199). An open reads the root's
  `zarr.json` and builds every group and array below the group it opens
  from the consolidated metadata there, with no listing and no other
  metadata read; before, it read every node's own `zarr.json` and listed
  every group below the root. On the S3 stand-in of the test suite, a tree
  open of a store of 10 groups of 3 arrays (41 nodes) sends 1 request
  instead of 51 (zarr-python reads 1 `zarr.json`), one of 79 groups and
  238 arrays 2 instead of 396 (its root's `zarr.json` and the one
  coordinate chunk it pre-fetches). Measured on release builds (`maturin
  build --release` of the commit before, `maturin develop --release` of
  this change) on a 12-thread Intel i7-9750H laptop, the median of 9 fresh
  processes of the second open in each, before and after alternated: on
  local disk 8.5 to 7.1 ms (41 nodes) and 60.6 to 53.4 ms (317 nodes); on
  the S3 stand-in with 5 ms added to each request 54.8 to 21.1 ms and 244.0
  to 72.9 ms, and for an `open_datatree(group=...)` one level deep 52.6 to
  24.2 ms and 172.5 to 43.9 ms. Stores without consolidated metadata open
  as before (the same requests; on the S3 stand-in 109.5 / 109.7 ms and
  289.9 / 289.9 ms for an open of the root).
  A default `open_datatree(group=...)`, which opens the group's subtree
  and then each ancestor to merge their variables (#200), reads the root's
  `zarr.json` once for all of them, and on a consolidated store takes every
  walk's nodes from that one read: 1 metadata request for a group 1, 2 or
  3 deep instead of 24, 23 and 22 (on a store without consolidated metadata
  the requests were unchanged, 27, 26 and 25: 26, 24 and 22 since [#214]).
  The walk of a subtree taken
  from consolidated metadata is a loop, and the map is kept in an arena,
  so a map naming a chain of thousands of groups opens on any thread.
  Behaviour changes, each as `engine="zarr"` behaves unless said:
  - **Consolidated metadata older than the store is trusted.** The tree is
    the map's. Before, the walk used the root's map only to name the
    root's direct children, read each of them from the store, and listed
    every group below them. So a group added below the first level after
    consolidation was in the tree and is no longer (a new `/g1/new`); a
    group added at the first level (`/g3`) was already left out of the
    tree, and an `open_dataset(group="/g3")` that opened it now raises
    `KeyError: group /g3 is not in the consolidated metadata of /; pass
    consolidated=False to read the store`. A removed group made the open
    fail (with `/g2` deleted, `KeyError: not found: group /g2 not found in
    store`); it now opens from the map, its values the fill value. A
    removed array is still in the tree, its values the fill value. Shapes,
    dimension names, attributes and data types are the map's (a data type
    changed in the store makes the read of the array fail, with
    `ValueError` here and in `engine="zarr"`). `consolidated=False` reads
    the store instead.
  - An open of a group below the root that does not merge ancestors
    (`open_dataset(group=)`, `open_groups(group=)`,
    `open_datatree(group=, include_ancestor_coords=False)`) reads the
    root's `zarr.json` first: one request more than before on a store
    without consolidated metadata at the root (`consolidated=False` leaves
    it out). A root that is missing, does not parse, is not a Zarr v3 group
    or that the credentials may not read (HTTP 403 or 401, a local file the
    process may not open) is taken as having no map, and these opens
    succeed as before, as does one whose map zarrs cannot read (it is
    ignored, as zarrs ignores it); any other error reading the root (a
    server error after the store's retries, an HTTP 400) now fails them
    with `RuntimeError: failed to read the consolidated metadata of /: ...`
    (a deliberate difference: going on would open the store's tree where
    the map may name another).
  - **A `group=` open of a consolidated store reads and parses the root's
    whole `zarr.json`**, however small the group, as zarr-python does: its
    time and memory grow with the store's map. It builds only the nodes it
    needs (the group's subtree and its ancestors' children; every other
    entry is parsed as JSON and skipped, never read as metadata) and lets
    the map go before anything is decoded. Measured on release builds on a
    12-thread Intel i7-9750H laptop, local disk, the median of 3 fresh
    processes of the second open in each: for a store of 2,000 groups of
    10 arrays (a root `zarr.json` of 8.9 MB), `open_dataset(group="/g1")`
    takes 0.028 s and peaks at 127 MiB (the interpreter alone 81 MiB),
    against 0.0014 s and 110 MiB before (which read the group's own
    `zarr.json`) and 2.9 s and 195 MiB with `engine="zarr"`;
    `open_groups(group=)` and `open_datatree(group=)` with or without the
    ancestors' coordinates likewise (0.028 to 0.031 s, 127 to 128 MiB; the
    default `open_datatree(group=)` took 0.48 s and 420 MiB before, as it
    listed the root). On a store of 317 nodes 0.0013 s instead of
    0.0007 s. An open of the root of the 2,000-group store takes 2.71 s
    and 529 MiB, against 3.00 s and 575 MiB before. `consolidated=False`
    reads the group from the store instead. An entry of the map outside
    what the open needs is not checked: one zarrs could not read no longer
    makes the open ignore the map.
  - **A key of the map holding a name no node can have** (an empty name,
    `.` or `..`, as in `g/..`, `g//w` or `../w`) fails only the opens that
    take the children of the group it names a child of (the group named by
    its names before the first such one: `/g` for `g/..` and `g/../w`, the
    root for `..`), with zarrs's error: ``RuntimeError: failed to list arrays
    in /g: invalid node path invalid node name `..` in 'g/..'`` (an
    `open_dataset`) or `failed to list child groups in /g: ...` (a tree or
    groups open of `/g` or a group above it). It is never read as a path.
    An open of any other group opens, and the default
    `open_datatree(group=)` of a group below it leaves the key out of the
    ancestors it merges. Before, the opens of the root and every default
    `open_datatree(group=)` (whose ancestor walk read the root's map)
    failed with that error, and the other opens of a group below the root
    read the group from the store. So `open_dataset(group="/g")`,
    `open_groups(group="/g")` and `open_datatree(group="/g",
    include_ancestor_coords=False)`, which opened, now raise, as with
    `engine="zarr"` (which refuses the opens of that group for `g/..`,
    every open of the store for `g/../w`, its map not parsing, and opens
    `g/` with a child named ""); and a default `open_datatree(group=)` of
    any group the key does not reach, which raised, now opens.
  - A default `open_datatree(group=)` now walks each ancestor it merges
    before it decodes the subtree, on any store, consolidated or not: when
    both an ancestor and the subtree are broken, the error raised can be
    the ancestor's walk error where it was the subtree's decode error.
    Every open that succeeded still succeeds with the same result.
  - `consolidated=False` is now passed to the walk: it reads neither the
    root's consolidated metadata nor that of the group opened. On a
    consolidated store it lists the root where the walk named its children
    from the map, so it sends more requests than before: an
    `open_dataset()` of the root 6 metadata requests instead of 3, a tree
    open 28 instead of 27, a default `group=` open 3 deep 25 instead of 22
    (22 since [#214]);
    zarr-python reads 5, 45 and 13 `zarr.json` for the first two and the
    last without its ancestors. `consolidated=True` still raises
    `NotImplementedError`, now with a message that names the default and
    `consolidated=False`.
  - A store whose root has none but a group has (consolidated with
    `zarr.consolidate_metadata(path=...)`) takes that group's arrays from
    it, and the groups below it are those it names, each read from the
    store; an open of that group takes its whole subtree from it.
  - A node whose name holds an ASCII control character, which the local
    and S3 stores cannot address, is now taken from consolidated metadata
    as with `engine="zarr"`, where the open raised `RuntimeError`. When the
    node is or holds a dimension coordinate of its own, its pre-fetch fails
    the open with `ValueError` naming the key (with `lazy_indexes=True`,
    the load does); otherwise the open succeeds and the load raises
    `ValueError`. `engine="zarr"` opens and loads it.
  - A node whose name holds a backslash, in a consolidated store
    (#183): a full open is now `engine="zarr"`'s, including a group that
    only the map holds; it raised `KeyError`.
  - A node taken from consolidated metadata is refused as before when its
    open would refuse it (Zarr v2 metadata, a field marked
    `must_understand`, an unknown codec or data type), with the same error;
    a node the metadata describes correctly but whose own `zarr.json` is
    broken or missing no longer fails the open, as with `engine="zarr"`.
    An entry of Zarr v2 array metadata in the consolidated metadata of a
    Zarr v3 `zarr.json` raises the Zarr v2 `NotImplementedError` naming
    the array, where it raised `RuntimeError` (`engine="zarr"` raises
    `AttributeError`).
- A default `open_datatree(group=...)`, which merges the variables of the
  group's ancestors onto its root, now walks the group and every ancestor
  in one Rust call, and reads each `zarr.json` once ([#214], #200). The
  walks are those the open made before, one call each, in the same order:
  the group's subtree, then each ancestor alone, closest first. Before,
  each ancestor's listing read again the `zarr.json` of the group on the
  path below it, which that group's own walk had read; it now takes it
  from that read. Each ancestor's listing still reads its other children
  (siblings too, since only its metadata tells a group from an array, but
  nothing below a sibling). On a store without consolidated metadata a
  group 1, 2 and 3 deep in a 9-group store takes 26, 24 and 22 metadata
  requests instead of 27, 26 and 25 (with `consolidated=False` on a
  consolidated store likewise); a consolidated store still takes 1. An
  open that fails sends no request it did not send before: a group not
  found, or an array, fails before any ancestor is listed, with the same
  requests, and an ancestor that fails does so with the duplicate reads
  below it left out. On an icechunk
  repository opened by its path, the open builds the session once
  instead of once per walk (the group's and each ancestor's): 6 file
  opens under the repository instead of 12, 18 and 24 for a group 1, 2
  and 3 deep (counted with strace `openat`; a `Session` or `session.store`
  was already shared). The opened tree is unchanged, and so is every
  error: the subtree's error comes first, then each ancestor's, closest
  first, then the `KeyError` of an ancestor not found, with the same type
  and message (on S3, naming the missing ancestor's key). The private
  `_RootRead` and the `_root` keyword of `_rustytree.open_datatree`, which
  shared the root's read between the separate walks (#199), are gone; the
  private `_ancestors` keyword takes their place.
- A read by a boolean mask or a list of positions holds about half the
  memory per position it did, and a dense one reads 2 to 10 times faster
  ([#215], #206): an outer key (`isel` by a mask or a list) no longer
  goes through xarray's `explicit_indexing_adapter`, which copied its
  positions and took their differences, and evenly spaced positions are
  recognised without taking their differences whole. Values are
  unchanged; one error is not: an empty slice with a negative step beside
  an array, such as `isel(y=[0, 2], x=slice(2, 5, -1))`, now reads as
  empty, as NumPy reads it, where it raised `IndexError` (as
  `engine="zarr"` still does; the same slice alone still raises). The
  measurements are in `docs/architecture.md`, under the memory of a read
  of positions.
- A read of several shards that is not exactly a set of whole shards, of an
  array whose only codec is `sharding_indexed` (a whole shard plus a slot of
  the next, every inner chunk of two shards cut by a stepped or listed
  selection or by points), no longer has zarrs decode
  a shard whose every inner chunk it touches whole when its inner chunks
  hold at least 4 KiB decoded each ([#208], #193); a read of exactly whole
  shards is unchanged. The shard is still fetched whole with one
  request, as zarr-python fetches it; its index is now read from those
  bytes and its inner chunks are decoded on the decode runtime, in at most
  64 tasks a shard, as the inner chunks of a partial read are. zarrs decoded
  the shard into one buffer, converted it into a second and gathered the
  selection into a third, each the size of the shard. A shard of smaller
  inner chunks is still decoded whole by zarrs, which is faster for many
  small inner chunks, but in such a read its index is now checked first,
  and dropped before zarrs decodes the shard. So in a read this change
  covers, a shard read whole whose index has an entry whose end wraps `u64`
  raises `ValueError` where zarrs panicked, whether its inner chunks are
  decoded one by one or by zarrs. Every other read still handed such a
  shard to zarrs unchecked and panicked, until [#222] (#210, under Fixed):
  any read that touches only one shard, whether it covers it exactly or
  not; a read of exactly whole shards; and any read of an array with a
  codec around `sharding_indexed`.
  A chunk that lies wholly inside a by-chunk
  read is no longer gathered into a copy before it is written to the
  output. Values and requests are unchanged. Measured on release builds
  (`maturin develop --release` of this change and of the commit before it,
  each in its own environment) on a 12-thread Intel i7-9750H laptop, from
  a local-disk store and a local icechunk repository, each figure the range
  over three runs of the median of 15 reads in a fresh process; peak memory
  the growth of peak RSS over one read in a fresh process, three runs.
  32 MiB shards of 512 KiB inner chunks plus one slot of the next shard
  (the case of #193): 56.7-57.2 to 31.3-32.5 ms (zarr-python 31.8-33.2 ms)
  on local disk and 65.6-66.3 to 38.8-43.0 ms (zarr-python 42.1-43.2 ms)
  on icechunk; page faults 43k to 27k. With 256 KiB zstd inner chunks:
  50.9-51.1 to 22.4-22.6 ms. 2,000 points across two 32 MiB shards:
  42.5-43.8 to 23.4-24.0 ms and 128-133 to 20 MiB of peak growth. Every
  16th row of two 32 MiB shards grew peak RSS by 24-26 MiB instead of
  132-134 MiB. Over shards of 64 to 16,384 inner chunks of 4 KiB to 1 MiB
  (shards up to 64 MiB of `float32`, a shard plus one element), reads took
  as long as before or up to 2.1 times less; with inner chunks of 256 B or
  less, decoded whole as before, as long as before. Shards of one-byte
  inner chunks (`int8` (1,048,576) in shards of 131,072, index checked, then
  decoded whole by zarrs) peak a little higher than before, as the index (16
  bytes per inner chunk) is decoded once more in each decode task. The size
  of the residue depends on the method. When a read of seven shards plus one
  element is the first read of a fresh process, it grows peak RSS by up to
  about 2 to 8 MiB more than before, depending on the index codecs. With
  the index stored as `bytes` and `crc32c`: 31.5-36.7 against 31.6-32.7 MiB
  here (zstd inner chunks: 39.6-40.1 against 36.0-36.6), and 34.6-38.1
  against 31.9-36.3 in review measurements. With `bytes` alone: 27.6-34.7
  against 21.4-27.9 (review). After a small warm-up read in the same
  process, the two builds' ranges overlap (review). What did not improve,
  or got heavier: a read of a whole shard plus a slot peaks about as
  before or slightly higher, as one shard's parts are all collected before
  they are copied out and the fetched shard stays until its last inner
  chunk is decoded (512 KiB inner chunks 74.3-74.6 against 73.0-73.8 MiB;
  256 KiB zstd 72.0 against 69.9-70.1 MiB; uncompressed 70.9-71.9 against
  66.5-66.8 MiB; a 64 MiB uncompressed shard of 1 MiB inner chunks 153
  against 129 MiB; a 32 MiB uncompressed shard of 512 KiB inner chunks
  75.4-76.2 against 67.0-67.1 MiB; 64 MiB shards of 16,384 inner chunks of
  4 KiB 136.8-138.1 against 131.1-131.8 MiB; other 64 MiB shards 1 to 3 MiB
  more); a read of exactly one shard is still decoded whole by zarrs
  on the calling thread (#210); unsharded reads that cut a chunk stay slower
  than zarr-python (a 32 MiB uncompressed chunk plus one slot: 43.4-44.0 ms
  against 21.6-22.0 ms, from 54.9-57.2 ms). An uncompressed chunk of more
  than 12 MiB read from icechunk still peaks at about twice its size
  (#194): the second copy is made inside icechunk 2.5.0, which splits the
  request and collects every part before joining them; icechunk-python
  alone shows the same growth (31.8 MiB for a 16 MiB chunk, 16.4 MiB with
  `ideal_concurrent_request_size` raised past it).
- An array whose `rectilinear` (or zarrs `rectangular`) chunk grid gives a
  dimension by edges or run-length runs that are regular in effect (all of
  one size but a last one no larger, such as `[[1, 10000000]]` or
  `[[4, 2], 2]`) is no longer listed chunk by chunk at open ([#221], #218).
  The walk read such a dimension's runs one chunk at a time and handed a
  list of every chunk's size to Python, which `_compact_chunk_sizes`
  collapsed back to one int. `walk::grid_chunk_sizes` now clips the
  declared runs to the shape run by run (`clipped_runs`), applies xarray's
  `_compact_chunk_sizes` rule to them (`regular_size`) and hands over the
  first size alone where it holds, as for a dimension declared uniform; a
  dimension that is not regular in effect is still listed whole, as it is
  reported. `encoding["chunks"]`, `["preferred_chunks"]`, `["shards"]` and
  the dask chunks are unchanged: they equal `engine="zarr"`'s for 9 more
  run-length layouts in `tests/test_chunk_grids.py` on plain, consolidated
  and icechunk stores, and an exhaustive unit test checks the rule against
  the chunk-by-chunk listing and xarray's rule for every declaration of up
  to three runs of sizes and counts 1 to 3 on every extent. Measured on
  release builds (`maturin develop --release` of this change and of
  `main` at 6bbb91d) on a 12-thread Intel i7-9750H laptop with other jobs
  running, local disk, a fresh process per open, three runs each, peak RSS:
  one run of 1e7 chunks of 1 (`[[1, 10000000]]`) opens in 199 to 208 ms
  with a 339 MB peak, against 423 to 463 ms and 491 to 492 MB before; the
  same dimension declared uniform (`[1]`) takes 130 to 136 ms and 110 MB on
  both builds. A dimension that is not regular in effect
  (`[2, [1, 10000000]]`) is unchanged (405 to 420 ms against 417 to 440 ms,
  492 MB on both). Timed step by step in Rust, the work this removes was the
  per-chunk list (37 ms, 77 MB), its conversion to a Python list (50 to
  63 ms, 76 MB) and Python's compaction of it (124 to 139 ms, 152 MB at
  its peak); the new reading of the runs takes no measurable time. The
  rest of the difference is zarrs's own: zarrs 0.23 lists a run-length
  dimension's chunks with their offsets when it builds the array (72 to
  92 ms, a 231 MB peak and 155 MB kept for 1e7 chunks), so an open of such
  a run still grows with its number of chunks, outside rustytree.
- A read of part of one shard that touches its every inner chunk (all but an
  element, a stepped slice, some columns, points) decodes the shard inner
  chunk by inner chunk, as a read of several shards does ([#208], [#223]),
  when that is estimated to hold at least 2 MiB less than zarrs's decode of
  the whole shard ([#242], #210). The estimate takes the shard's decoded and
  stored sizes, what the selection takes from it, and the inner chunks that
  are decoded or wait to be copied at once, whose number follows the CPU
  count: a shard must be large next to its inner chunks. On 12 CPUs, of zstd
  shards stored in 27 to 30% of their size, all but the last element of
  a shard is read by inner chunk from 64 MiB of 1 MiB inner chunks, 32 MiB of
  512 KiB, 16 MiB of 64 KiB and 8 MiB of 64 KiB, but decoded whole, as before,
  from 32 or 16 MiB of 1 MiB, 8 MiB of 256 KiB and 4 MiB of 64 or 256 KiB;
  every 8th element is read by inner chunk from 32 MiB of 1 MiB, 8 MiB of 256
  KiB and 4 MiB of 64 KiB, and decoded whole from 16 MiB of 1 MiB and 4 MiB of
  256 KiB. On 4 CPUs all but the last element of 32 MiB of 1 MiB, and every
  8th element of any of these, is read by inner chunk. Decoded whole on any
  host: nearly all of an uncompressed shard, and over half of a shard of
  strings, which by inner chunk held more; a shard of about 1 MiB or less; one
  of inner chunks under 4 KiB; a read of exactly one shard or of exactly whole
  shards, which for a numeric dtype already holds only its output and the
  stored shards; and a shard of an array with a codec around
  `sharding_indexed`. Values and requests are unchanged. Measured on release
  builds of this change and of `main` at `df1da1a`, `float32` in a plain store
  on local disk, 12-thread Intel i7-9750H laptop also running other work, five
  runs each, the builds alternating: the growth of peak RSS over one read in a
  fresh process, this change (`main`), in MiB: all but the last element of a
  shard, zstd, 64 MiB of 1 MiB inner chunks 95.5 to 97.9 (139.2 to 139.7), 32
  MiB of 512 KiB 49.7 to 53.1 (70.2 to 70.7), 64 MiB of 4 KiB 106.0 to 110.3
  (129.1 to 129.6); blosc lz4 with shuffle, 64 MiB of 1 MiB 105.1 to 110.1
  (145.0 to 145.4); every 8th element, 64 MiB of 1 MiB, zstd 50.1 to 56.1
  (139.5 to 139.7), lz4 58.1 to 58.3 (144.6 to 145.3), uncompressed 95.9 to
  96.6 (128.2 to 128.3); every 2nd, uncompressed, 112.5 to 116.0 (127.9 to
  128.3). The median time of 15 such reads, in ms: all but the last element of
  a shard, zstd, 64 MiB of 1 MiB inner chunks 36 to 40 (74 to 78), 32 MiB of
  512 KiB 18 to 21 (38 to 45), 64 MiB of 4 KiB 51 to 54 (81 to 101); blosc lz4
  with shuffle, 64 MiB of 1 MiB 31 to 34 (67 to 72); every 8th element, 64 MiB
  of 1 MiB, zstd 28 to 30 (56 to 70), lz4 19 to 21 (51 to 56), uncompressed 48
  to 51 (73 to 80); every 2nd, uncompressed, 60 to 62 (84 to 94).
- In a read of several shards, a shard read whole and decoded inner chunk by
  inner chunk ([#208]) no longer holds all of its decoded parts until the
  last is ready when what the read takes from it outgrows the fetched shard:
  each batch is then copied into the output as soon as it is decoded
  ([#223], #212). The trade is sized by what the selection takes from each
  inner chunk, not by the decoded inner chunks: a shard whose taken elements
  exceed its stored size by no more than the batches that can wait to be
  copied (an uncompressed shard, or a share of a compressed one no larger
  than its stored size plus that margin: in the measured zstd and blosc lz4
  stores, 64 MiB shards of 1 MiB inner chunks stored in 17.0 to 19.1 MiB,
  every 4th element or fewer) still sends its parts together, as before:
  streamed, it saved nothing and peaked higher. The margin is what the
  largest batch takes times the batches that can wait, 17 on this 12-thread
  machine: with one 1 MiB inner chunk a batch, every 4th element takes 16
  MiB of such a shard against a margin of 4.25 MiB, so it would stream from
  a shard stored in less than 11.75 MiB, and every 8th from one stored in
  less than 5.875 MiB. The chunk tasks of a read now send what they read to
  the calling thread through a channel of at most 4 waiting values, instead
  of returning it when they end. Values and requests are unchanged. Measured
  on release builds of this change (`4c7a2d2`), of `main` (`b5711c9`) and of
  `main` before #208 (`0d2c91d`) on a 12-thread laptop, from a local store
  of `float32`, the growth of peak RSS over one read in a fresh process,
  five runs each, builds alternating, this change (`main`; before #208): a
  shard plus one element, zstd, 64 MiB of 1 MiB inner chunks 94.7-103.4
  (144.8; 142.2-142.5) MiB, 64 MiB of 4 KiB inner chunks 104.9-112.9
  (137.5-138.1; 131.3-131.5), 32 MiB of 512 KiB inner chunks 50.5-51.6
  (74.7; 72.9-73.4); blosc lz4, 64 MiB of 1 MiB inner chunks 101.3-109.3
  (154.2-154.3; 148.5-148.8); every 2nd element of two such 64 MiB shards,
  zstd 112.3-118.4 (149.1-151.1; 265.5-267.2), blosc lz4 121.9-129.2 (153.6;
  269.5-271.3); columns 0:512 of 1024 of two 64 MiB 2-D shards, zstd
  113.1-116.2 (149.2-152.1; 258.7-269.0), blosc lz4 115.9-124.6 (153.7;
  268.6-274.1); the #208 table's 32 MiB zstd shards plus one slot 48.3-51.4
  against 71.7 MiB from a plain store and 52.8-56.5 against 76.4-76.5 from
  icechunk. In these stores every 4th, 8th, 16th or 64th element and columns
  0:64 collect, as `main` does (zstd, every 8th element: 68.8-74.5
  (67.6-75.5; 265.7-266.5)). Uncompressed shards peak as with `main`, still
  above their figure before #208 (64 MiB of 1 MiB inner chunks 152.4-153.5
  (153.0-153.3; 129.0-129.4)). Streamed reads are faster than with `main`
  (zstd, 64 MiB of 1 MiB inner chunks: 41.2-42.9 ms against 51.0-52.3; the
  median of 15 reads in a fresh process, five runs). Collected reads take
  about as long as with `main`; two were slower in all five runs, their
  ranges above `main`'s: blosc lz4, every 4th element, 43.4-45.1 ms against
  42.2-43.2, and uncompressed, 64 MiB of 4 KiB inner chunks, 77.3-79.0
  against 76.7-77.3. In ten more runs with the build order swapped each run,
  their ranges overlap `main`'s: 45.0-46.5 against 43.1-46.3 and 71.9-73.4
  against 71.6-74.1.
- The request-counting tests share one deep test store and one pair of
  request counters, in `tests/conftest.py` beside `sent_requests` ([#225],
  #209): `deep_tree` (over `group_dataset`), `rustytree_requests` (the
  requests of one open on the S3 stand-in) and `zarr_python_gets` (every
  key an `engine="zarr"` open reads, through a `LocalStore` counting `get`
  and `get_sync`). `tests/test_metadata_reads.py` and
  `tests/test_consolidated_metadata.py` each carried a copy, and
  `tests/test_s3_plain_store.py` a third of the S3 counter; each module now
  filters what it needs, so a change to how requests are counted is made
  once. The two modules' values differed (`arange(4.0) * i` and
  `* (i + 1)`), and each keeps its own. The three modules collect the same
  197 tests, all passing, before and after, and no layout, bound or
  assertion changed: dropping a request from the S3 counter fails the same
  13 tests with the old copies and the shared helpers, and not counting
  zarr-python's `get` the same 14.
- The 0.7.0 entry of [#150] says when xarray's time dtype inference is paid
  ([#230], #229): it said every open inferred each CF time variable's
  dtype, but since [#149], also in 0.7.0, a tree open has xarray decode one
  group per group layout, so it pays the inference once per layout's time
  variable (in every group when [#149] leaves a layout or the options to
  xarray); an `open_dataset` pays it per time variable of its group.
  Counted in release builds of v0.7.0 and of `main` (5b76f9c), with a
  counting wrapper on xarray's inference, on a local 185-group tree from
  `benchmarks/synthetic_tree.py` (184 CF time variables) and a 16-group
  tree with three layouts (16 CF time variables), 3 fresh processes each:
  5 and 3 calls per `open_datatree` or `open_groups`, default or lazy, one
  per time variable for an `open_dataset` of each group, and 184 and 16 for
  `engine="zarr"` with the same coder. Docs only.
- Timing figures in this changelog and in `docs/` that predate the
  *Measurements* rule of `docs/contributing.md` now name their build
  ([#227], #188). Where the pull request recorded it, the figure says
  "release build" (#145's walk and open in `docs/architecture.md`, the
  KLOT open of #19 and the local repeat opens of #127) or is re-measured
  where it was a dev build (#171's helper cost, about 0.6 and 0.9 ms
  instead of 0.5 and 0.8 ms). #134's first open without `icechunk`, its
  200-group open and its getter were re-measured in a release build of
  that change (bcfb7ab): about 120 ms longer instead of about 100 ms, 655 /
  721 / 664 ms instead of 849 / 856 / 906 ms, 5.5 µs per array. #150's
  0.11 ms per CF time variable and #169's per-dask-chunk cost, which are
  xarray's and dask's, carry their release-build re-measurement beside
  them. Network-bound figures on KLOT and MRMS whose build was not
  recorded now say so. No number was changed without a measurement.
- A root `zarr.json` the credentials may not read is told by the error's
  kind, not by its text ([#228], #211). A `group=` open of a plain store
  takes such a root as having no consolidated metadata (since [#207]); it
  recognised the refusal by the wording of `object_store`'s and the
  operating system's messages, because `zarrs_object_store` hands every
  error on as text, so a change of wording in a dependency could have
  turned the open into a failure, or a failure into an open, with no
  compile error. The plain stores' `RangedReads` now reads a whole value
  itself, with the same one `GET`, and on that read and on its read of one
  byte range gives `object_store`'s `PermissionDenied` (HTTP 403) and
  `Unauthenticated` (HTTP 401), and on a local store any error whose cause
  is the operating system's refusal (`io::ErrorKind::PermissionDenied`),
  as an I/O error of that kind; the walk tests the kind. The requests and
  error messages are unchanged, an HTTP 403 or 401 still opens the group
  and any other S3 error still fails it. A local root now counts as
  refused, and opens the group, when the operating system refuses to open
  it or to read it, with `EACCES` or `EPERM`; before, only an `EACCES`
  refusal of the open did. That is two widenings, both of a root that
  cannot be read either way: a root whose open is refused with `EPERM`
  ("Operation not permitted", such as a macOS privacy-protected folder),
  and a root that opens but whose read is refused with `EACCES` or `EPERM`
  (a FUSE or network filesystem, an LSM or fanotify hook), each of which
  failed the open before.
- A pointwise read of an array whose chunk grid is not `regular`
  (`rectilinear`, zarrs's `rectangular` and `zarrs.regular_bounded`) no
  longer lists every chunk along each point dimension ([#231], #220). Each
  such read asked zarrs for the start of every chunk and held them all,
  however few points it was for. It now asks only for the chunks that hold a
  point, or for every chunk where the dimension has no more chunks than there
  are points (`AxisGrid` in `src/array.rs`), so what it builds is bounded by
  the number of points. Values and requests are unchanged. Measured on
  release builds (`maturin develop --release`) of this change and of `main`
  at a20493d on a 12-thread Intel i7-9750H laptop, local disk, five fresh
  processes per case with the builds alternating, medians over them of the
  median of seven later reads in each: five points of an array with 1e7
  chunks along a dimension, read through the array handle, take 0.16 to 0.22
  ms against 173 to 221 ms on the four such grids measured (0.16 ms on a
  `regular` grid), and the first read's growth of peak RSS is 1.30 to 1.40
  MiB against 76.7 to 76.9 MiB. Through `isel` they take 14.9 to 15.9 ms
  against 196 to 228 ms, and the peak does not change (152 MiB, 152 before):
  xarray makes an index array as long as each dimension, with either engine,
  before it hands over the points.
- The placeholder chunk grid the codec keys of `encoding` are described
  over is built in one place, `placeholder_chunk_grid` in `src/array.rs`
  ([#232], #217). `ZarrsArrayHandle.codec_metadata` gave it for a `regular`
  grid only; for any other (`rectilinear`, zarrs's `rectangular` and
  `zarrs.regular_bounded`) it kept the array's shape and grid, and
  `_placeholder_grid` in `backend.py`, now removed, rewrote the document
  before zarr-python parsed it. zarr-python gets the same documents as
  before, and `encoding` and values are unchanged. The string is also the
  key of the codec cache and part of the signature a tree open reuses a
  variable's setup and decode plan by, so arrays that differ only in such a
  grid or in their shape now share one parse, one setup and one plan, as
  arrays on `regular` grids do, instead of having one each (sharded arrays
  on `regular` grids still share only with the same shard shape). As for
  `regular` grids, a warning xarray's CF decode issues is then issued once
  for such groups of one layout, not once per group.
- The pointwise read says two things more directly ([#235], #203).
  `_vectorized_indexing_method` stores the number of positions it reads
  along each other axis when it plans the axis, instead of computing it
  again after the read, and `PointSelection` in `src/array.rs` groups its
  sorted points with `slice::chunk_by` and looks for the end of a chunk's
  points only after their start. Values, requests and the order of the
  points are unchanged.
- The multi-agent PR review of `REVIEW.md` runs fewer agents ([#233]), after
  an audit of its first 53 runs. On the deep tier the security finder runs
  only when a security-relevant path changed, in every round. From round 2 on
  the interop finder no longer runs, and the read-correctness finder runs
  only when the fix commits touch the read path. Two verifiers vote on each
  finding, and the third only where its vote could change whether the finding
  is kept, its severity or its disposition; a finding both reject shows `0/2`
  and the severity its finder gave. `tools/review/pr-review.workflow.js`
  takes a new optional input, `gates`: the output of test gates already run,
  which reviewers use instead of running full suites again. A fix commit
  that changes only comments may now skip its review round, as one that
  changes only tests or docs could. `tools/review/models.json` has a new
  `light` profile, Sonnet finders and Opus verifiers, that whoever starts a
  review can pass for a Markdown-only PR; it is a trial. The tiers, the
  round-1 read finder, the vote, the default models and the shape of the
  result are unchanged. No code or test changes.

- More of the test suite's hand-written store builders are the shared ones
  ([#234], #196). The vanilla and icechunk builders of
  `test_eager_fetch.py`, `test_string_arrays.py`, `test_tree_pickle.py`,
  `test_decode_plan.py`, `test_encoding.py`, `test_open_threads.py`,
  `test_pickle.py`, `test_special_names.py`, one of `test_partial_shards.py`
  and the four store fixtures of `tests/conftest.py` go through `write_store`
  or `write_icechunk`. `write_store` also takes `"zarr"` for a plain store,
  the name some modules' test ids use. Builders that need the repository
  object, a writable session, a `Session`, uncommitted changes or a
  virtual-chunk config keep their own code, as do the reproducer of #66, kept
  verbatim, and the one-call plain-store fixtures. The last peak-memory
  child script, of `test_consolidated_metadata.py`, runs through
  `peak_child_growth`, which now takes the child's environment and a timeout;
  that test keeps its two threads per pool and its 48 MiB bound. One
  comparison of `test_partial_shards.py` uses `assert_same_array`, so it now
  checks shape and dtype as well as the values. No bound changed, no
  assertion was dropped, and the collected test ids are the same. Test-only.

### Fixed

- Opening a store whose array declares a huge chunk grid no longer kills
  the process ([#224], #219). zarrs lists every chunk that a `rectilinear`
  (or zarrs's `rectangular`) axis given by edges declares, run-length runs
  expanded and chunks past the array's end included, when it opens the
  array. A `zarr.json` declaring a run of 2**40 chunks
  (`"chunk_shapes": [[[1, 1099511627776]]]`) made that allocation fail and
  the interpreter abort with no Python exception, from `open_datatree`,
  `open_dataset` and `open_groups`, on plain, consolidated and icechunk
  stores; runs of 2**28 to 2**31 chunks were killed for memory in a 2 GB
  container first, and one of 2**62 raised `PanicException`. Before zarrs
  builds an array, rustytree now refuses with `ValueError` a grid it would
  list more than 33,554,432 (2**25) chunks of along all its axes together,
  naming the array, the axis and the count, and a grid whose chunks along
  an axis end past 2**64 - 1, where zarrs's chunk offsets wrap, naming the
  array and the axis. The walk of a plain store (from a listing or
  consolidated metadata), the walk of an icechunk session and the reopen of
  a pickled array handle all check it. `engine="zarr"` lists every declared
  chunk too: it raises `MemoryError` from 2**33 chunks on. A run of 2**25
  chunks of 1 (`open_datatree`, a fresh process under a 2 GB memory cap
  without swap, three runs, peak RSS, release build `.so` md5
  `dd3dec72f0f37934679d338e1501bf44`) opens here in 0.37 to 0.38 s at
  877 MB whether the array's shape is `[10]` or `[33554432]`; zarr-python
  takes 24 to 26 s and 1.67 GB on `[10]` and is killed for memory on
  `[33554432]`, which it opens with a 6 GB cap in 36 to 38 s at 2.14 GB.
  Grids under the bound open as before,
  with the same chunks and at the same cost: on release builds of this
  change and of the commit before it, opens of a store of 200 regular
  arrays (0.17 s, 111 MB), of a run of 1e7 chunks (0.21 to 0.25 s, 337 MB)
  and of 1e7 chunks not regular in effect (0.42 to 0.55 s, 490 MB) did not
  change (12-thread Intel i7-9750H laptop, local disk, five fresh processes
  per build, alternating, peak RSS).
- A literal `group=` open no longer fails where 0.7.0 raised ([#189], [#195], #181):
  with `ValueError: dimension 't' already exists as a scalar variable` when
  a scalar `t` (of the group or of a closer ancestor) meets an ancestor's
  variable on `t`, or an ancestor's scalar `t` meets a variable on `t`; and
  with `AlignmentError` when an ancestor's variable has a dimension of
  another length than the group's (such as the group's own copy of an
  ancestor's dimension coordinate). The ancestor variable that raised is
  left out of the merged root.
- The merged root of a literal `group=` open keeps its group's closer
  ([#189], #182); it had none, while every other node has one.
- An open of a `group=` on a writable icechunk session with uncommitted
  changes outside that group ([#190], #178). icechunk's
  `Session::list_nodes(group)` returns the committed nodes under the group
  and every uncommitted node of the session, wherever it lies, and the walk
  kept them all. An uncommitted array whose parent group lay outside the
  requested group (a new `/b/u` under a committed `/b`, or a new array in
  an ancestor of the group, the root included) failed `open_datatree` and
  `open_groups` with
  `RuntimeError: icechunk: arrays under /b have no parent group`, where
  `engine="zarr"` opens the group; an uncommitted group outside it (a
  sibling `/ab` of `/a`) was walked, its coordinates pre-fetched and, in
  `open_datatree`, decoded, then dropped. The walk now keeps only the group
  and its descendants, by whole path segments, so the tree, the groups and
  the values match `engine="zarr"` on the session's store. Uncommitted
  nodes inside the group, deleted nodes and nodes moved in or out of it
  show as before; `open_dataset(group=...)`, `group="/"` and
  `group_filter` open as before. A `group=` that names an array now
  raises `RuntimeError: group '/a/v' is an array, not a group` (a
  `ValueError` since [#239]) from
  `open_datatree` and `open_groups` on any icechunk session, committed or
  not. Before, these two raised
  `RuntimeError: icechunk: arrays under /a have no parent group` when that
  array, or any uncommitted array of the session, lay under a committed
  group, and `KeyError` (`group ... not found in store`) otherwise: new
  `/n` and `/n/w` with nothing else uncommitted (`group="/n/w"`), or a new
  `/v` in a repository with nothing committed (`group="/v"`). Those inputs
  change type; the others change only the message. A missing `group=` on a
  session with an uncommitted array under a committed group outside it
  raised that `RuntimeError` from `open_datatree` and `open_groups`, and
  now raises `KeyError`, as `open_dataset` already did. Unchanged:
  `open_dataset` raises `KeyError` for a `group=` that names an array,
  and a repository whose root node is
  an array raises
  `RuntimeError: icechunk: arrays under / have no parent group` from every
  opener (both the same `ValueError` since [#239], #191). Read-only
  sessions, and writable ones with no uncommitted node outside the group,
  send the same requests as before; one with uncommitted groups outside
  the group no longer fetches their coordinates. `open_groups` no longer
  filters the walk's groups itself (#172 added that filter for the
  uncommitted groups).
- The peak-memory tests measure their reads with zarrs's rayon pool pinned
  to 4 decode threads ([#205], #196). Only the one-chunk reads of [#192]
  and the pointwise reads of [#202] did; a read whose decode runs on that
  pool, such as a shard's inner chunks, grows about 0.3 MiB per thread, so
  the others depended on the host's CPU count wherever their reads reach it.
  On a 12-CPU laptop the pin moves none of their figures (their reads
  decode on rustytree's own runtime, which still follows the CPU count, up
  to 16 threads), so it guards hosts with many cores and later changes. The
  child script, the `clear_refs` reset and the subprocess call around it are
  one helper in `tests/conftest.py` (`peak_read_growth`, over
  `peak_child_growth`) instead of a copy in each of five modules; the
  vanilla and icechunk store builder (`write_store`) and the byte-for-byte
  comparison (`assert_same_array`) are shared too. No bound changed and no
  assertion was dropped. The old child of `test_stepped_reads.py` built a
  dense boolean mask from a 16 MB float64 array and freed it before every
  one of its reads, which raises glibc's dynamic mmap threshold; its
  stepped and list reads now measure from a clean child (3 to 6 MiB, as
  before), while the mask read keeps that prelude: its 16 MiB bound was
  measured in that state, and from a clean child the same read grows 19 to
  23 MiB (#206). Test-only.
- An array with a `rectilinear` chunk grid (chunks of different sizes
  along a dimension, such as `[4, 3, 1, 1, 1]`) is reported as
  `engine="zarr"` reports it ([#213], #204). Its values were read correctly,
  but the open reported the grid as regular, with every chunk the size of
  the first: `encoding["chunks"]` and `["preferred_chunks"]` held chunk
  `(0, 0, ...)`'s shape, so `chunks={}` cut dask chunks of that size across
  the stored chunks (one per row for `[1, 5, 4]`), and `to_zarr` of the
  opened data silently wrote a regular grid. For a rectilinear shard grid
  `shards` and the codec keys (`compressors`, `filters`, `serializer`,
  `fill_value`) were missing and `chunks` held the first shard's shape; for
  any rectilinear grid the codec keys were missing unless
  `zarr.config.set({"array.rectilinear_chunks": True})` was active during
  the open. Now `chunks`, `preferred_chunks` and `shards` give per dimension
  an `int` where the chunks are regular in effect (`[4, 4, 2]` is `4`, as
  before) and the tuple of the chunk sizes, clipped to the shape, where
  they are not; a sharded array's `chunks` is its inner chunk shape;
  `chunks={}` gives one dask chunk per stored chunk (shard), as with
  `engine="zarr"`, and `to_zarr` raises xarray's `TypeError` for a
  rectilinear grid, as from `engine="zarr"`. The codec keys are given
  whatever the grid and the zarr config. The walk takes the chunk sizes of
  a non-`regular` grid from its configuration (`walk::grid_chunk_sizes`,
  the var dict's `chunk_sizes`): each chunk's size along a dimension given
  by its edges, the one size along a dimension declared uniform (a
  `rectilinear` dimension given by one int, every dimension of zarrs's
  `zarrs.regular_bounded`), so such a dimension costs the same whatever its
  number of chunks. A dimension given by its edges is listed chunk by chunk
  where its chunks are not regular in effect; where they are, it is
  reported by one size without a list since [#221] (#218), and costs at
  open only what zarrs takes to build the grid. A
  `zarrs.regular_bounded` array with a dimension of length 0 now opens,
  that dimension reported as `(0,)`; the open raised a `ValueError` before.
  `_zarr_codec_encoding` parses such an array's codecs over a regular
  placeholder grid. Regular grids are reported, opened and
  read as before, with the same requests.
- A shard read whole whose index has an entry whose end wraps `u64` now
  fails every read with `ValueError`, where zarrs 0.23.14 panicked and
  Python got `pyo3_runtime.PanicException` ([#222], #210). A shard zarrs
  decodes whole fails with zarrs's own message (`zarrs read failed: ...
  The shard index references out-of-bounds bytes. The chunk may be
  corrupted.`); one decoded inner chunk by inner chunk ([#208]) fails with
  rustytree's (`zarrs read failed: rustytree: the shard index gives inner
  chunk [0, 0] an invalid byte range`). [#208] checked the index in a read
  of several shards that is not exactly a set of whole shards; every other
  read still handed the shard to zarrs's whole decode unchecked: a read of
  one shard, whether it covers it exactly or not (a slice, a stepped slice,
  points), a read of exactly whole shards, of a fixed-size or a
  variable-length dtype, any read of an array with a codec around
  `sharding_indexed` (a compressor after it, a transpose before it), and
  any shard of shards (nested sharding), whose inner shards zarrs decodes
  whole within it. Every whole decode of a chunk now goes through
  `decode_checked` or `decode_into_checked` (`src/shards.rs`): when the
  array-to-bytes codec is `sharding_indexed`, they decode the index from
  the fetched bytes and check that every inner chunk it lists lies inside
  the shard, with zarrs's own error, before zarrs decodes the shard. A
  compressor after the sharding codec is decoded first, once, and zarrs
  gets the rest of the chain; the index of a transposed shard is that of
  the transposed shape. When the array's metadata nests a sharding codec in
  another's inner codecs, every inner shard a shard's index lists as
  written has its own index checked too, to the depth the codecs nest,
  with any transpose or compressor around it (such a compressor is then
  decoded twice); an array without nested sharding does no more than
  before. A read of exactly whole shards of a variable-length
  dtype, which zarrs's own read served, is now made by rustytree in the
  same way (on the calling thread, with zarrs's number of chunks in
  flight), and each shard's elements are moved into the output instead of
  cloned. Values are unchanged (checked against `engine="zarr"` on vanilla
  zarr and icechunk stores), and each read still sends one `get` per shard.
  The check decodes the index once more (zarrs decodes it again). Measured
  on release builds (`maturin develop --release` of this change and of the
  commit before it, each in its own environment) on a 12-thread Intel
  i7-9750H laptop, from a local-disk store and a local icechunk
  repository, each figure the median (and range) of four interleaved runs
  of the median of 15 reads in a fresh process, peak memory the growth of
  peak RSS over one read in a fresh process: one 32 MiB zstd shard read
  exactly in 16.5 (15.3-17.7) against 15.8 (11.4-16.6) ms on local disk
  and 18.9 against 18.0 ms on icechunk, peak 41.1 against 40.8 MiB; one
  512 KiB shard in 0.52 (0.41-0.57) against 0.41 (0.39-0.47) ms on local
  disk and 0.76 against 0.75 ms on icechunk. The cost grows with the
  index: a shard of 131,072 one-byte inner chunks (a 2 MiB index) read
  exactly took 19.6 against 17.3 ms uncompressed and 26.6 against 24.9 ms
  with zstd, and peaked 1.1 to 1.5 MiB higher; exactly one shard of 16,384
  strings peaked 3.9 against 3.4 MiB, in the same time. Exactly two shards
  of strings: 7.3 against 7.8 ms. A read of one shard that touches every
  inner chunk without covering it is still decoded whole by zarrs on the
  calling thread, until [#242] (#210, under Changed).

## [0.7.0] - 2026-12-19

A minor release. These changes can affect existing code; each is described
in full in its entry below:

- rustytree links Icechunk 2.5 ([#155]): an `icechunk` session passed to
  rustytree must come from the Python package `icechunk>=2.5.0,<2.6`, so
  the Python and Rust icechunk share a minor; a session from 2.4 is not
  supported. rustytree also requires `xarray>=2026.12.0` ([#151]).
- `group=` is normalised as `engine="zarr"` normalises it ([#170]):
  `open_dataset(group="a/./b")` (any `.` segment) now raises `ValueError`,
  and so does a `..` segment (it raised `RuntimeError`); a backslash in
  `group=` is a separator (`"a\\b"` opens `/a/b`), so a node whose name
  holds a backslash can no longer be selected with `group=`; `"//a/b"`
  opens `/a/b`.
- A plain Zarr store opened as `s3://bucket/prefix` now opens the store at
  the prefix ([#141]); earlier releases dropped the prefix and opened the
  bucket root, a different tree. A prefix `object_store` cannot represent
  (`a//b`, a `.` or `..` segment, a control character) raises `ValueError`.
- On a local store, a group or array whose name holds a control character
  (tab, newline) raises `RuntimeError` naming it ([#132], [#139]); under a
  root with consolidated metadata it raised a misleading `KeyError`. Names
  holding a non-ASCII or reserved character, which were left out of the
  tree, now open.
- Groups and arrays whose names start with `__` now appear in the tree
  ([#175]); a `__` directory holding Zarr v2 metadata or an invalid
  `zarr.json` now fails the open, as one with an ordinary name does.
- The main runtime keeps at most 64 blocking threads, for the whole process
  ([#174]): local file operations beyond that wait for a free thread.
- With `lazy_indexes=True`, an ancestor's dimension coordinate shadowed by
  a descendant's variable of the same name is read at open by default
  ([#171]).
- A partial read of a sharded array reads only the inner chunks it touches
  ([#161]). Shard indexes are kept across reads only on icechunk, and of a
  virtual shard only when its reference pins the object's ETag or a
  modification time more than an hour old ([#168]); on a plain store every
  read reads the index again.
- Default CF time decoding goes through xarray's
  `CFDatetimeCoder(infer_dtype="metadata")` ([#150]): a coder passed as
  `decode_times` is used as given, some dates that need cftime now raise
  `ValueError`, and xarray's time warnings are issued a different number of
  times.
- `encoding` now holds the codec keys `engine="zarr"` reports, so `to_zarr`
  of a tree opened with rustytree writes the source's codecs, fill values
  and shards instead of xarray's defaults ([#134]). For a sharded array
  `encoding["chunks"]` is the inner chunk shape, and
  `to_zarr(..., zarr_format=2)` of a dataset opened with rustytree raises
  `ValueError`, as after an `engine="zarr"` open.
- In a process forked after an open, a read of more than one chunk now
  always hangs, also on a local store ([#140]); fork after an open remains
  unsupported.
- A warning xarray issues from the CF decode of a group is issued for the
  first group of each planned group layout of an open, not for every group
  ([#149]).

### Added

- `xr.open_groups(engine="rustytree")`: the backend implements
  `open_groups_as_dict`, which `xr.open_groups` calls ([#172], #143). xarray's
  stub ran instead: `NotImplementedError`, also with `drop_variables=` or
  `chunks=`, and `TypeError` with `group=`, a decoder keyword or another
  backend keyword. It
  returns one Dataset per group, each decoded on its own as `open_datatree`
  decodes it (decode plans and `lazy_indexes` included), with nothing
  inherited, aligned or merged, so a store whose groups do not align into a
  DataTree opens. Keys and Datasets match `engine="zarr"`: absolute paths,
  or, with `group=` (`"/"` too), paths relative to it, `"."` for the group
  itself; `group=` is normalised as for `open_datatree` ([#170]). It takes
  the keywords of `open_datatree` except `include_ancestor_coords`;
  `group_filter` keeps the groups `open_datatree` keeps, by absolute path,
  and a missing `group=` raises `KeyError` (`engine="zarr"` raises
  `GroupNotFoundError`). `open_datatree` is
  unchanged: it now shares the walk and the per-group decode with
  `open_groups_as_dict` (`_walk_groups`, `_group_datasets`). Documented in
  `docs/usage.md` with an xarray limitation of every engine:
  `xr.open_groups(chunks=...)` gives same-named variables of different
  groups one dask name.
- `REVIEW.md` and `tools/review/pr-review.workflow.js`: the guide and the
  Claude Code Workflow script for a multi-agent review of a PR ([#165]).
  The guide states, per area, what a failure looks like in rustytree (read
  correctness against `engine="zarr"`, requests and memory, the backend
  contract, wire formats, `unsafe` and FFI, security, dependencies, tests,
  docs), the evidence rules, what is always flagged (a missing or wrong
  `CHANGELOG.md` entry among them; Dependabot bumps within existing pins
  are exempt), which paths a person must approve, and how review rounds,
  fix commits and follow-up issues work. The script tiers a PR by its
  changed paths and the changed Rust files that contain `unsafe`, runs one
  finder per area plus a security pass and two skill audits, and keeps a
  finding only when 2 of 3 verifiers judge it real.
  `tools/review/models.json` sets the models. `docs/contributing.md` says
  how to run it. No code or test changes.

### Changed

- rustytree now requires `xarray>=2026.12.0` ([#151]); the floor was
  `2026.9.0`. Nothing else changes in this entry: it prepares the use of
  `CFDatetimeCoder(infer_dtype=...)`, which xarray added in 2026.12.0
  (xarray PR #11304). From that release `engine="zarr"` also reports a
  sharded array's `preferred_chunks` as the shard shape, as rustytree does,
  so the encoding comparison with `engine="zarr"` no longer leaves that key
  out.
- Bump the pinned `icechunk` from 2.4.1 to 2.5.0 and `zarrs_icechunk` from
  0.7 to 0.8 (which requires `icechunk ~2.5.0`; 0.7 requires `~2.4.0`)
  ([#155]). An `icechunk` session passed to rustytree must now come from the
  Python package `icechunk>=2.5.0,<2.6`: the Python pin in the `dev` extra
  moves there so the Python and Rust icechunk keep sharing a minor. Users on
  icechunk-python 2.4 must upgrade to 2.5. Both crates come from crates.io.
  `typetag` stays at `=0.2.22` (icechunk 2.5.0 still requires `^0.2.22`)
  and the MSRV stays at 1.95. No Rust logic changed (`src/logging.rs`
  gets a comment-only edit). Between 2.4.1 and 2.5.0 icechunk's `Session`
  serde types and icechunk-python's `PythonCredentialsFetcher`
  (`icechunk-python/src/config.rs`) are unchanged, so the credential-fetcher
  shim is unchanged. `aws-config` (1.13.4), `aws-sigv4` (1.6.6) and
  `aws-sdk-s3` (1.163.0) are unchanged too; of the AWS crates only
  `aws-smithy-types-convert` moves. Icechunk's virtual chunk references and
  their `ETag` / modification-time checks, which the shard-index caching of
  [#161] relies on, are unchanged as well (`virtual_chunks.rs` and
  `icechunk-format`'s `manifest.rs` are identical in both releases). Lock
  movement beyond the
  icechunk crates: `aws-smithy-types-convert` 0.61.1 → 0.62.0, `rlimit`
  0.11.0 → 0.12.0, and `gloo-timers` 0.4.1 added (a wasm-only dependency
  of `icechunk` 2.5.0; `backon` keeps 0.3.0). Version references are
  updated in the README support table, `docs/usage.md` and
  `docs/architecture.md`; the AWS SDK notes in `src/logging.rs` and
  `tests/test_logging.py` now name the SDK versions instead of the icechunk
  minors.
  Verified: `cargo test --locked --no-default-features` (153/153) and the
  full `pytest` suite (2498 passed, 13 skipped) against a `maturin develop`
  build linked to icechunk-python 2.5.0 on Python 3.12, including the
  `dask.distributed` test, `tests/test_partial_shards.py` and the
  network-gated anonymous-S3 smoke (`RUSTYTREE_S3_SMOKE=1`). Session bytes
  written by icechunk-python 2.4.1 for a local repo still open under
  icechunk 2.5.0, but that is not supported: keep both sides on 2.5.
- For a sharded array, `encoding["chunks"]` is now the inner chunk shape,
  as `engine="zarr"` reports it, instead of the shard shape ([#134], #128).
  The shard shape is in the new `encoding["shards"]`.
  `encoding["preferred_chunks"]` stays the shard shape, so a `chunks={}` open
  gives the same dask chunks as before. Code that reads `encoding["chunks"]`
  of a sharded array sees a different value.
- `to_zarr(..., zarr_format=2)` of a Dataset or DataTree opened with
  rustytree now raises `ValueError`, as it does after an `engine="zarr"`
  open ([#134], #128): the new codec keys in `encoding` are Zarr v3 codecs,
  which a Zarr v2 array cannot take (``Zarr format 2 arrays do not support
  `serializer` ``, or a `shard_shape` error for a sharded array). The same
  holds for `to_zarr(..., mode="a")` adding a new variable to an existing
  Zarr v2 store. Earlier releases wrote these with xarray's defaults. Drop
  the encoding first: `ds.drop_encoding()`, or for a DataTree
  `tree.map_over_datasets(lambda ds: ds.drop_encoding())`. Appends and
  region writes onto existing stores, and `to_netcdf`, are unchanged; see
  `docs/usage.md`, *Encoding*.
- Default time decoding now uses xarray's public
  `xr.coders.CFDatetimeCoder(infer_dtype="metadata")` ([#150]), new in
  xarray 2026.12.0 (xarray PR #11304), the minimum [#151] already raised
  the requirement to, instead of replacing xarray's private
  `xarray.coding.times._decode_cf_datetime_dtype` around each group's
  decode. For `decode_times` not given, `True` or `None`, rustytree passes
  xarray `CFDatetimeCoder(use_cftime=use_cftime, infer_dtype="metadata")`
  (with `use_cftime=None` beside it) and, for an unset `decode_timedelta`,
  `CFTimedeltaCoder()`, so timedeltas decode as with `decode_times=True`
  (one with a `dtype` attribute such as `"timedelta64[s]"` stays
  `timedelta64[s]`); `False` and `decode_cf=False` are unchanged; a
  per-variable mapping is resolved variable by variable, an empty one
  (`decode_times={}`, which xarray reads as default decoding for every
  variable) included; for it, as with xarray, bounds variables still do not
  take their time variable's `units` (see `docs/usage.md`, *CF time
  decoding*). An open of
  ordinary CF times still reads none of them, and gives the same tree: the
  structure fingerprints of the lazy and the default open of
  `s3://nexrad-arco/KLOT` at snapshot `5F7N7BAV89G7F06VK21G` (185 groups,
  2,309 variables, 184 CF time variables, all inferred from metadata) are
  identical to those of the code before this change. What a user can see
  change:
  - A `CFDatetimeCoder` passed as `decode_times` is now used as given. With
    its default `infer_dtype="data"` (for example
    `CFDatetimeCoder(time_unit="s")` or `CFDatetimeCoder(use_cftime=True)`)
    xarray reads the first and last values of every CF time variable at
    open, two reads each, and on a lazy open of the dimension coordinates
    too; earlier releases read none. Add `infer_dtype="metadata"` to the
    coder to avoid them. The dtype declared is then xarray's own: float
    seconds `[0, 0.5, 1, 1.5]` with `time_unit="s"` are declared
    `datetime64[ms]` where earlier releases declared `datetime64[s]` (on a
    lazy open, and for a non-index variable) and read `datetime64[ms]`.
    `CFDatetimeCoder(infer_dtype="data")` is the way to get xarray's
    default inference with default settings; there is no other switch.
  - Where metadata cannot decide, xarray reads the first and last values
    at open, also with `lazy_indexes=True`: with `use_cftime` unset and a
    standard calendar, when dates near the reference date need cftime (a
    reference date `datetime64[ns]` cannot hold, such as `days since
    0001-01-01` or `days since 1000-01-01`, or one before 1582-10-15) or
    overflow (`days since 2262-04-11`). Earlier releases read nothing and
    declared the dtype of dates at the reference date. `days since
    0001-01-01` with dates in 2000 was declared `object` (on a lazy open,
    and for a non-index variable) with a `SerializationWarning` ("Unable to
    decode time axis") and read as `datetime64[ns]`; it is now declared
    `datetime64[ns]` with no warning, as on `engine="zarr"`.
  - Values that need another dtype than the one inferred now raise
    `ValueError` ("... decode to object, not to datetime64[ns] as inferred
    from metadata ..."), as on `engine="zarr"` with
    `decode_times=CFDatetimeCoder(infer_dtype="metadata")`. With a standard
    calendar and an in-range reference date, a date past 2262 (`days since
    2000-01-01` with a value of 400000) makes a default open raise at open
    when the variable is a dimension coordinate (its index decodes it), and
    raise at the first read otherwise and on a lazy open. Earlier releases
    opened such a coordinate with cftime dates, and declared other such
    variables `datetime64[ns]` and read cftime dates. A default
    `engine="zarr"` open gives cftime dates; pass
    `decode_times=xr.coders.CFDatetimeCoder(infer_dtype="data")` for that.
    Without cftime, or with `use_cftime=False`, the exception is the one
    earlier releases raised (`ImportError`, `OutOfBoundsTimedelta`).
  - A zero-length CF time variable whose reference date `datetime64[ns]`
    cannot hold (`days since 0001-01-01` in an array created empty, to be
    appended to) now makes a `lazy_indexes=True` open of the whole tree
    raise `ValueError` ("unable to decode time units ... with 'the default
    calendar'") at open, with cftime installed: metadata cannot decide and
    there are no values to read. `engine="zarr"` raises the same, and a
    default open already raised; earlier releases opened it lazily
    (declared `object`), and a read of such a variable that is not a
    coordinate raised. Open
    it with `decode_times=xr.coders.CFDatetimeCoder(use_cftime=True,
    infer_dtype="metadata")` (cftime dates for every CF time variable) or
    `decode_times=False`.
  - With the deprecated `use_cftime=` keyword, xarray's `FutureWarning`
    about it (same text and category) is now issued by rustytree once per
    `open_dataset` or `open_datatree` call where default time decoding takes
    the keyword, and reported at the caller's line, as `engine="zarr"`
    reports it. xarray issues it once per variable it decodes, time or not,
    so under an "always" filter `engine="zarr"` gives one per variable and
    rustytree one per open; this is deliberate. rustytree decides it from
    the arguments, before the store is read, so it also warns in a few
    cases where xarray stays silent because no variable is decoded: an
    empty group, every variable dropped or named with `False` in a
    `decode_times` mapping, a `use_cftime` mapping naming no variable of the
    opened group (or only dropped ones), or an open that then fails. Under
    a filter that turns `FutureWarning` into an error these opens raise. Earlier releases passed the
    keyword on to xarray and gave one per variable too. Under Python's
    default filters what is printed depends on how often xarray's time
    decoding enters `warnings.catch_warnings()`, which resets the
    once-per-location record: earlier releases printed 1 or 2 per open and
    rustytree now prints 1 per open, also when the same line opens again
    if the open decodes a CF time variable (the record is reset in
    between); `engine="zarr"` prints 1 with
    `use_cftime=True`
    and about one per time variable with `use_cftime=False` (41 on a tree
    of 20 groups with 2 time variables each). Warning from
    each decode, as the metadata coder enters `catch_warnings()` for every
    time variable, would have printed 40 on that tree.
  - A reference date xarray finds ambiguous (`days since 1-1-1`) now
    gives xarray's `SerializationWarning` ("Ambiguous reference date
    string") two to three times per time variable under Python's default
    filters, as `engine="zarr"` does with
    `decode_times=CFDatetimeCoder(infer_dtype="metadata")`: xarray's
    metadata inference issues it, then the read of the first and last values
    that follows (metadata cannot decide such a reference date) issues it
    again, and a time variable that is a dimension coordinate adds one when
    its index is built; xarray's time decoding enters
    `warnings.catch_warnings()` between them. On a tree of
    20 groups, each with a `time` dimension coordinate and one other time
    variable, that is 100 warnings on a default open and 80 on a lazy one
    (`engine="zarr"` with the metadata coder: 99); earlier releases printed
    21 and 1, as xarray's default inference still does
    (`decode_times=xr.coders.CFDatetimeCoder(infer_dtype="data")`: 21 on a
    default open, and it reads the first and last values of every CF time
    variable). rustytree does not filter or deduplicate xarray's warnings.
    A zero-padded reference date (`days since 0001-01-01`) does not give
    this warning. xarray's other `SerializationWarning`, for dates that
    need cftime ("Unable to decode time axis into full numpy.datetime64
    objects"), repeats the same way whether the reference date is padded
    or not: 60 and 40 on that tree, whose dates are in year 1, against 21
    and 1 in earlier releases.
  - The per-process cache of inferred time dtypes is gone: xarray infers
    the dtype of each CF time variable it decodes, about 0.11 ms per call
    (re-measured in a release build at 96ce70b on a 12-thread i7-9750H:
    0.108 to 0.109 ms per call of xarray's inference alone, no store,
    KLOT's units, best of 5 x 20,000 calls in each of 3 fresh processes).
    Since [#149] a tree open (`open_datatree`, `open_groups`) has xarray
    decode the first group of each group layout only, so it pays this once
    per layout's time variable, not per group (again in every group of a
    layout [#149] leaves to xarray); an `open_dataset` pays it for each
    time variable of its group. Counted in a release build of v0.7.0 on a
    local 185-group tree from `benchmarks/synthetic_tree.py` (184 CF time
    variables), the same in 3 fresh processes: 5 calls per `open_datatree`
    or `open_groups`, default or lazy (about 0.5 ms, derived from that
    count and the per-call cost), and one per time variable over an
    `open_dataset` of each group. This change was timed before [#149],
    when an open inferred every one of KLOT's 184 time variables: a cold
    `lazy_indexes=True` open of KLOT, the first of a fresh process, took
    1.163 s [1.081 - 1.379, fastest 1.028] instead of 1.135 s
    [1.043 - 1.398, fastest 0.972] (median [quartiles]; 30 alternated
    fresh processes per
    build, the two builds in one environment, anonymous, same laptop and
    network; dev or release build not recorded, network-bound): about 0.03
    to 0.05 s slower, inside the spread of the network.
  - A default open no longer imports `dask` (xarray 2026.12's default
    index pass no longer asks whether a coordinate is a dask collection);
    a `lazy_indexes=True` open already imported none.
  - The private `rustytree.backend._metadata_only_datetime_dtype`,
    `_TIME_DTYPE_CACHE`, `_TIME_DTYPE_CACHE_SIZE` and `_ArrayOnly` are
    removed; no rustytree code writes a private attribute of
    `xarray.coding.times` any more (the decode records of [#149] read one,
    `_decode_cf_datetime_as`).
- The main runtime keeps at most 64 blocking threads (`BLOCKING_THREADS` in
  `src/runtime.rs`; tokio's default is 512), so an open or a read of a local
  store no longer starts a thread per file read ([#174], #146).
  `object_store`'s `LocalFileSystem` runs every file operation on that pool,
  and the walk of a plain Zarr store reads the `zarr.json` of every group
  and array at once: the first open of a local 200-group plain store peaked
  at 253 threads in the process (226 to 360 over 16 runs), and 150 groups
  added 130 to 499 threads, also on one CPU. It now peaks at 112, whatever
  the number of groups. The cap is a fixed constant with no setting, above
  what one read keeps in flight: 32 chunk fetches of an unsharded array
  (checked at compile time), and at most 40 ranged requests of a read of a
  sharded array by inner chunk (4 shards of 10, from zarrs's split of the
  32 between shards and inner chunks; checked by a unit test).
  Behaviour change: local file operations beyond the cap wait in tokio's
  queue for a free thread, a queue they share with icechunk's own blocking
  jobs and hyper's DNS lookups; this holds for every open and read of the
  process (process-global). Measured on a 12-CPU laptop with release builds
  (medians of 8 fresh processes, alternated with the code before this
  change): open and walk
  times of 61- and 200-group plain and Icechunk stores are unchanged within
  run-to-run noise (200-group plain store: first open 0.84 to 0.87 s on
  both), as are caps of 32 and 128; a 64-chunk, 84 MB read of a local Zarr
  v3, sharded or Icechunk array reads at the same 3.9 to 4.6 GB/s from one
  thread or eight at once. Peak threads with eight reads at once: Zarr v3
  132 instead of 300, Icechunk 132 instead of 249, sharded 114.5 instead of
  107 (one read: Icechunk 124 instead of 237, the others about the same).
  `max_concurrency`, its default of 32 and what it bounds are
  unchanged: its docs (`docs/architecture.md`, `docs/usage.md`, comments in
  `src/walk.rs`) now say it gates group discovery and the eager pre-fetches,
  not the per-group metadata phase, lazy reads or the chunks of a read.
- A read of part of a sharded array now reads the shard index and only the
  inner chunks it touches, as zarr-python 3.4 does ([#161], #160). It used to
  read every shard the selection touched whole: one 0.26 MB slot of a
  16.8 MB shard read 16.8 MB (on a local store, release builds on a 12-CPU
  laptop, medians of 15 fresh opens: 11 to 12 ms, against 0.5 ms now and
  1.5 ms with zarr-python), and
  one slot of a 288-slot shard of an icechunk store on S3 took 27 s and
  494 MB over a home connection, against 0.4 to 0.9 s and 0.6 MB now
  (zarr-python: 0.4 s, 1.2 MB; dev builds, times set by the network). A
  shard whose inner chunks the selection all touches is still read whole
  with one request. Of any other shard the read
  fetches the index, then the byte ranges of the inner chunks holding a
  selected position (stepped selections included), nearby ranges joined
  into one request with zarr-python's limits (gaps up to 1 MiB, requests up
  to 16 MiB, 10 at once per shard); the requests are the ones zarr-python
  sends, key and range alike, on the new tests. Within one read each
  shard's index is read once. On icechunk, whose session reads one
  snapshot, a dataset also keeps the indexes it has read (up to 1 MiB per
  array), so reading a time series one slot at a time reads each index once
  (zarr-python reads it for every read; another slot of the same S3 shard
  then takes 0.13 to 0.2 s, in a dev build). Of a virtual shard (part of
  an object outside the repository, which can be rewritten), the index is kept only if the
  reference pins the object's ETag, or a modification time more than an
  hour past, so that icechunk refuses the read of a rewritten object with
  an error; any other virtual shard's index is read on every read, as on a
  plain store ([#168]). On a plain local or `s3://` store, which can be rewritten while the dataset is
  open, every read reads the indexes again, as zarr-python does, so a
  rewritten shard reads as it is now: one more small request per read. On
  those stores a read of one byte range is now one ranged `GET` (it was a
  `HEAD` and a `GET`). Unwritten inner chunks and shards still read as the
  fill value; values are unchanged, and compared byte for byte with `engine="zarr"` on local Zarr v3 stores
  and icechunk.
  Arrays that are not sharded, and a sharded array whose codecs add
  anything to `sharding_indexed`, read as before.
- Of the shard indexes a dataset opened on icechunk keeps ([#161]), it does
  not keep the index of a virtual shard that can change without icechunk
  noticing ([#168], #166). Such a shard is part of an object outside the
  repository, which another writer can rewrite while the dataset is open;
  read with the index kept from the first read, the inner chunks that moved
  would read as another inner chunk's values or as the fill value, with no
  error (as they did between [#161] and [#168], which no release contains).
  The index is kept only if the shard's reference pins the
  object's ETag, or pins a modification time more than an hour before the
  index read started (by this machine's clock): icechunk refuses to read
  an object modified after the pinned second, so any later rewrite is then
  refused with an error. A reference that pins neither, or pins
  a time within that hour or in the future (which a rewrite stamped at or
  before it still passes), has its index read on every read, as on a plain
  store (one more small request per read of that shard), and the dataset
  reads the shard as it is now, as a fresh `engine="zarr"` open does; a
  later read, once the pin is an hour old, keeps it. Past the one-second
  granularity of the pin, the hour must cover the sum of how far the
  store's clock lags this machine's and how long a write takes to become
  visible after the store stamps it (S3 stamps an upload when it starts):
  with clocks within seconds of each other that leaves nearly the hour for
  an upload, and with a clock 15 minutes off (where S3 starts refusing
  signed requests) about 45 minutes; an object whose modification time is set back on purpose is outside what a
  last-modified pin protects, for icechunk as for rustytree. Native and
  inline shards keep their index, and a handle revived from a
  pickle decides the same way. The check looks the shard's reference up in
  the session the dataset reads through, the reference a writable session
  holds uncommitted included, once per index read; it normally sends no
  request (only if icechunk evicted that manifest from its cache since the
  index read; on the S3 store of [#161] the requests of a read of one slot,
  the next slot of the same shard and a slot of another shard are the same
  as without the check, one by one). A lookup that fails keeps nothing.
  Plain stores, arrays that are not sharded, whole shard reads and the
  pickle state are not affected.
- A read that touches several chunks now fetches and decodes them in parallel
  ([#140], part of #97). `read_subset` runs its read with `block_on` on the
  calling Python thread, and every chunk of a multi-chunk read was decoded
  there, one after another, while no other fetch was polled, so one read used
  one core whatever `max_concurrency` was. Now each chunk is fetched in its
  own task on rustytree's runtime and decoded on a second, decode-only runtime
  with one thread per logical CPU (`available_parallelism()`, which follows
  cgroup CPU quotas) and never more than 16, at most 32 chunks of one read in
  flight at once (fewer for a sharded array, which zarrs also decodes in
  parallel within a chunk) and at most that many decodes at once. On a read
  that cuts chunks or steps through them, only the selected elements leave the
  decode thread. What a read holds besides its output is the encoded bytes of
  the chunks in flight and one chunk being decoded per decoder: more than the
  one chunk at a time of before for small selections of large chunks (a 0.9 MB
  cut from 200 chunks of 480 KB grew peak RSS by 11 to 17 MB on a 12-CPU
  laptop, about 1 MB per decoder, so about 19 MB at the cap of 16,
  extrapolated, not measured on a larger host), less for large reads of whole
  chunks, which no longer hold a second, converted copy of the result. The cap
  bounds this on any host; it costs nothing on the 12-CPU laptop, and its cost
  above 16 CPUs was not measured.
  Whole chunks of a fixed-size dtype are decoded straight into their part of
  the output through zarrs's `ArrayBytesFixedDisjointView`, and NumPy gets
  those bytes as a view, without the copy zarrs's own read makes (`bool` keeps
  the copy, which checks each byte). A read of one chunk, and a whole-chunk
  read of a variable-length `string` array, still run on the calling thread.
  Values, dtypes and shapes are unchanged: the new tests compare every numeric
  dtype, big-endian and uncompressed chunks, unwritten and ragged edge chunks,
  sharding, 0-D arrays and both string dtypes, read whole, by chunk, cut and
  stepped, byte for byte with `engine="zarr"`, on a local Zarr v3 store and a
  local Icechunk repository. The first chunk that fails fails the read with
  its error; the other chunk tasks are aborted and awaited first, and a panic
  in one reaches Python as a `PanicException`, as before. One behaviour
  change: in a process forked after an open, a read of more than one chunk now
  always hangs, also on a local store, where such reads used to work, because
  its chunks run on runtime threads that a forked child does not have; fork
  after an open remains unsupported (`spawn` and `forkserver` work).
  `max_concurrency` still bounds the open (its metadata requests and how many
  eager coordinate pre-fetches run at once), not lazy reads; the read limit is
  a fixed constant with no setting. `unsafe_cell_slice` (already in
  `Cargo.lock` through zarrs, same version) becomes a direct dependency; no
  package is added to the lock. Measured with release builds on a 6-core,
  12-thread laptop against
  the code before this change (medians of 3 runs, one process each), one call reading 64 chunks of
  (1, 720, 1832) `float32` + zstd from a local store: whole chunks 477 to 2
  837 MB/s on Zarr v3 and 489 to 2 212 MB/s on Icechunk (zarr-python: 717 and
  1 062); a selection cutting every chunk 559 to 1 137 and 540 to 1 035 MB/s;
  every second element of the last axis 325 to 733 and 294 to 654 MB/s; a
  one-chunk read unchanged. A default open of a local store of 61 groups with
  multi-chunk coordinates, which pre-fetches them through the same read, takes
  0.349 s instead of 0.387 s (Icechunk: 0.392 s instead of 0.449 s). Read
  anonymously from `s3://nexrad-arco/KLOT` over the same laptop's network, a
  64-chunk read was network-bound and about the same: 135 MB/s before, 140
  after, zarr-python 141 (an earlier build of this change, dev or release not
  recorded; medians of 3, wide spread).
- An Icechunk open no longer starts a thread per group ([#145], #137). The
  walk built each group's arrays from the snapshot (CPU work, no I/O) as one
  `spawn_blocking` job per group, all at once, and tokio's blocking pool
  started a thread for nearly every group: 236 threads in the process right
  after an open of a 185-group remote tree on a 12-CPU laptop, gone 10 s
  later. The builds now run on the decode runtime of [#140], at most one per
  logical CPU (and 16) at once; an open starts that runtime if no read has
  (its threads are kept, as the main runtime's are). On a local 200-group
  repository opened by path (1200 arrays, release builds, medians of 8 fresh
  processes) the
  peak during the first open went from 261 to 82 threads, the walk from 12 to
  9 ms, and the open took the same time (0.378 s before, 0.373 s after).
  The threads of rayon's global pool, which zarrs starts from whichever
  thread first needs it, are now named `rustytree-decode` instead of
  `rustytree-tokio`. On local disk, file reads still run on the blocking pool
  (`object_store`'s `LocalFileSystem`): the eager pre-fetch starts some, and
  the walk of a plain Zarr store started hundreds on a large tree until
  [#174] capped the pool; a remote store's reads do not use the pool.
  `max_concurrency` is unchanged.
- An `open_datatree` of more than one group decodes each group layout once
  ([#149], following #148). A layout is a group's variable names with, for
  each, its dtype, dimension names, attributes and codec setup; the walk now
  gives every variable a signature string holding those (`sig` in the dict
  `_rustytree.open_datatree` returns), built off the GIL. The first group of
  each layout in an open is decoded by xarray's `decode_cf_variables`,
  exactly once, and every later group of that layout is rebuilt from a
  record of how xarray made each decoded variable: the
  `_ElementwiseFunctionArray` functions over the input array, and where each
  attribute and encoding entry came from. Each variable's setup (dtypes,
  decoded `_FillValue`, codec keys of `encoding`) is made once per
  signature. Both caches belong to the one open and are dropped with it;
  nothing changes process-wide state (warning filters and
  `xarray.coding.times` included). Every group of an open is decoded with
  the same options, so the options are not part of a record's key; an open
  uses records only when every decoding option is of a recognised type
  (plain values, exactly `CFDatetimeCoder` and `CFTimedeltaCoder` with plain
  settings, [#150]'s `CFDatetimeCoder(infer_dtype="metadata")` and
  `CFTimedeltaCoder()` of a default open included, `dict` mappings of those
  by variable name, and lists of names), so records are used on default
  opens and with the forms of `decode_times`, `use_cftime` and
  `decode_timedelta` the tests cover. A CF time variable decoded with
  metadata inference keeps xarray's check of each decoded chunk in replayed
  groups: values that need another dtype raise the same `ValueError`, at the
  same moment, as without records. Anything a record cannot reproduce
  exactly is decoded by xarray as before: a time dtype xarray inferred from
  the first and last values (a caller's
  `CFDatetimeCoder(infer_dtype="data")`, and default decoding where metadata
  cannot decide, such as `days since 0001-01-01` with a standard calendar),
  another step declaring a `datetime64`, `timedelta64` or `object` dtype,
  another wrapper (`dtype: bool` variables, non-native byte order, character
  stacking), a new mutable attribute or encoding value, `object` inputs, and
  any error while making or replaying a record (logged at DEBUG level on
  `rustytree._decode_plan` with its traceback and the group's path); every
  group of an open with a decoding option of another type (a coder
  subclass, for example) is decoded by xarray. An error raised by xarray's
  decode itself propagates unchanged. In every `open_datatree` of more than
  one group (records on or off) and every `lazy_indexes=True` `open_datatree`, the
  group Datasets are now built as the `Coordinates` of all their variables
  with the data variables demoted (`Coordinates.to_dataset()`,
  `reset_coords`), public API that skips the constructor's merge; a group
  with a variable named like a dimension it is not the coordinate of, or
  with a repeated dimension name, and any failure of that route (logged at
  DEBUG level on `rustytree.backend`), is built by the constructor.
  `open_dataset` gives the same result as before (its variables are built by
  the same code as a tree open's, with the public `Variable` constructor),
  and so does a one-group `open_datatree`. The opened tree is the same:
  variables, dims, dtypes, attributes, encodings, coordinates, indexes and
  values, checked against an open without the records on local stores.

  The records rely on these xarray names that are not part of xarray's
  public API: `xarray.coding.common._ElementwiseFunctionArray` (its
  constructor and its `array`, `func` and `_dtype` attributes),
  `Variable._data`, the `fastpath=True` argument of the `Variable`
  constructor (used only in `_decode_plan`, for replayed variables; every
  input variable of every open is built with the public constructor),
  `xarray.coding.times._decode_cf_datetime_as` (read only, compared by
  identity), and `xarray.coding.times.decode_cf_datetime` and
  `decode_cf_timedelta`, which are not underscore-prefixed, but not part of
  xarray's exported API either (read only, compared by identity). Without
  the first three, or when they do not behave as expected, every group is
  decoded by xarray; without one of the time functions, only the layouts
  whose time steps it would recognise are. Nothing in xarray is replaced.

  Behaviour change: a warning xarray issues from its CF decode of a group (a
  `SerializationWarning` about several fill values, "Ambiguous reference
  date string" from metadata inference of a reference date such as
  `days since 1-1-1` that metadata can decide, ...) is now issued for the
  first group of each planned layout in an open, not for every group,
  because replayed groups do not go through xarray's decode: fewer copies of
  the same warning. It is still issued from `rustytree/backend.py`
  (`_node_to_dataset`). Warnings issued when values are decoded (an index
  built, a variable read) are unchanged, and so are all warnings of a layout
  whose time dtype is read from values, which is not planned (with default
  decoding, `days since 1-1-1` with a standard calendar is such a layout).
  Warnings issued when a `Variable` or a group Dataset is constructed (such
  as "Duplicate dimension names" for a variable `v(x, x)`) are still issued
  for every group, but from other lines of code, so the number of copies
  shown can differ from earlier releases: under an "always" filter (a
  replayed group skips the decode's own copies) and under Python's default
  filters (which show a warning once per location). The `FutureWarning` for
  the deprecated `use_cftime` keyword is still issued once per open, before
  any group is decoded ([#150]).

  The saving is in the Python decode step of each replayed group, and grows
  with the number of groups that share a layout; it is measured in the pull
  request. `benchmarks/open_group_plan.py` compares cold opens between two
  interpreters.
- "Dask and `chunks`" in `docs/usage.md` now says how to estimate what a
  `chunks={}` open costs ([#169], #136): about 0.15 to 0.2 µs and 48 bytes
  held after the open per dask chunk along each dimension of each variable,
  the same with `engine="zarr"` (dask's and xarray's cost, not set by the
  rustytree build; 0.125 to 0.138 µs in a release build at 96ce70b on a
  12-thread i7-9750H, local disk, conditions in `docs/usage.md` *Dask and
  `chunks`*), and
  about 1 kB per task when a computation materialises the graph. The 48
  bytes are memory held, not a bound on the peak, which was not measured at
  KLOT's size. On KLOT the estimate matches the full-tree open of 2026-12-02
  (21 s, 6.5 GB held; build not recorded, network-bound), which the section
  now gives next to the 2026-11-30 runs that did not finish; the 13.9 GB
  reached by one of those is marked unexplained. It adds that dask's private
  caches keep part of that memory after the tree is dropped, and documents
  `chunks="auto"`: a small graph, but a slower open on KLOT and a
  `NotImplementedError` on lazy variable-length string variables (with
  `engine="zarr"` too). An explicit `chunks={"<dim>": N}` stays the advice.
  No behaviour change: `preferred_chunks` stays the stored chunk shape, as
  with `engine="zarr"`.
- The local timings of [#161] in this changelog and in
  `docs/architecture.md` are now release-build figures; they were taken on
  dev builds, which made the old read of one slot (the whole shard) look
  about 7 times slower than in a release wheel (78 ms instead of 11 to
  12 ms) ([#184], #180).
  `docs/contributing.md` (*Measurements*) and `REVIEW.md` now ask for
  timing claims from release builds, labelled as such.
- Lockfile-only bumps from the Dependabot `cargo-minor` group ([#147],
  [#154], [#159]): `unsafe_cell_slice` 0.2.2 → 0.2.4, `serde` 1.0.229 →
  1.0.230, `serde_json` 1.0.154 → 1.0.157, `zarrs_object_store` 0.7.0 →
  0.7.1, `chrono` 0.4.45 → 0.4.46, `tokio` 1.54.1 → 1.54.2 and
  `tracing-subscriber` 0.3.23 → 0.3.24 (`zarrs_icechunk` 0.7.0 → 0.7.1,
  then 0.8 with [#155]).
- CI: the `pytest` jobs run the suite on 4 workers (`pytest -n 4`; the
  `dev` extra now includes `pytest-xdist`) and no longer wait for the
  `cargo` job ([#156]). Only pull request runs are cancelled by a newer
  push, so every run on `main` finishes and saves its Rust cache. The S3
  stand-in of `tests/test_logging.py` answers faster (shorter shutdown
  poll, Nagle off). `test_s3_secrets_never_printed` is folded into
  `test_only_allowlisted_targets_are_printed` and
  `test_s3_invalid_value_prints_only_the_error_line`, which already ran
  the same child for every one of its 18 cases between them and now check
  the secret markers first, so no check is lost.
- CI follow-ups to [#156] ([#158], #157). pytest runs with `-n logical`,
  one worker per logical CPU, instead of a fixed 4. The CF time tests
  without cftime move to their own job, `pytest without cftime (Python
  3.12)`, which runs next to the `pytest` jobs instead of after the 3.12
  one and restores the 3.12 cell's Rust cache without saving one. The
  Rust toolchain is pinned to 1.100.1 in the new `rust-toolchain.toml`
  (which also applies to local builds and the release wheels) and updated
  by Dependabot, so a new stable release no longer changes the compiler
  or the Rust caches of CI by itself. The Rust caches are keyed by the exact
  Python version: setup-python's `PKG_CONFIG_PATH` contains it, so after a
  Python patch release the `maturin develop` of a cell rebuilt libz-sys,
  aws-lc-sys and their dependents on every run without saving the result.
  CI builds with `CARGO_PROFILE_DEV_DEBUG=line-tables-only` and
  `CARGO_INCREMENTAL=0`, for a smaller target directory and caches.

### Fixed

- A local plain Zarr directory store now opens groups and arrays whose names
  hold a non-ASCII character or one of `` % # [ ] { } ^ ~ * ? | < > " ` ``
  ([#132], [#139], issue #123). `zarrs_object_store` percent-encodes
  those characters in each key and `object_store`'s `LocalFileSystem` kept the
  encoding in the file name it opened, so the key `é/zarr.json` looked for
  `%C3%A9/zarr.json`, while zarr-python writes `é/zarr.json`. With
  consolidated metadata at the root the open raised
  `KeyError: 'not found: group /é not found in store'`; in every other case
  (no consolidated metadata, a nested group, an array) the group or variable
  was left out of the tree with no error. The local store now reads the file
  whose name is the key itself, and the tree, `open_dataset(group=...)` and
  the values match `engine="zarr"`. A group or array that exists and whose
  name holds an ASCII control character (tab, newline), which
  `LocalFileSystem` cannot address, raises `RuntimeError` naming it; a child
  of a root with consolidated metadata used to raise a misleading `KeyError`.
  A `group=` name that does not exist is still a `KeyError`, whatever it
  holds. Icechunk repositories were not affected, and `s3://` stores are
  unchanged.
- Each variable's `encoding` now holds `compressors`, `filters`,
  `serializer`, `shards` and `fill_value`, equal to what `engine="zarr"`
  reports: zarr-python's own codec objects and fill-value scalars ([#134],
  #128). Earlier releases left them out, so `to_zarr` on a tree opened with
  rustytree wrote xarray's default codecs instead of the source's; it now
  writes the source's codecs, fill values and shards. The Rust array handle
  gains a `codec_metadata` getter (the array's metadata without attributes,
  dimension names, shape and, unless sharded, chunk shape), and zarr-python
  parses each distinct codec setup once per process. zarr-python is imported
  at the first open that has an array; an open already imported it whenever
  `icechunk` is installed, and without `icechunk` the first open of a process
  takes about 120 ms longer (114-140 ms instead of 5.9-6.3 ms for a one-array
  local store on local disk, the lowest to the highest of five fresh processes
  each; re-measured in a release build of this change, bcfb7ab, on a 12-thread
  i7-9750H, the code before it run as its own Python package on that build).
  The keys are left out, with no warning, where zarr-python is not importable
  or cannot parse the codecs (for example `packbits`, which rustytree reads
  and zarr-python does not know); the open and the reads are unaffected. On a
  local plain Zarr store of 200 groups and 4,000 arrays (9 interleaved opens
  each after a warm-up, in one process, on a 12-thread i7-9750H shared with
  other jobs; re-measured in a release build of bcfb7ab), the median open took
  655 ms before, 721 ms with the codec cache filled and 664 ms with it empty,
  all inside a spread of 577 to 828 ms; the getter costs about 5.5 µs per
  array (median of 7 passes over the 4,000 array handles).
- A plain Zarr store opened by `s3://` URL now honours the prefix and reads
  node names literally ([#141], issue #135). The prefix of
  `s3://bucket/prefix` was dropped, because `object_store`'s S3 builder takes
  only the bucket from the URL, so every key was read from the bucket root
  and a store opened only at the root of a bucket; it is now applied to every
  read and stripped from listings. Names holding a non-ASCII character or one
  of `` % # [ ] { } ^ ~ * ? | < > " ` `` were percent-encoded twice on the way
  to S3 (`é/zarr.json` was requested as the key `%C3%A9/zarr.json`), so with
  consolidated metadata at the root the open raised `KeyError`, and otherwise
  the group or variable was left out of the tree with no error. Each key is
  now sent encoded once, and the tree, `open_dataset(group=...)` and the
  values match `engine="zarr"`. When the store or `group=` is missing, the
  `KeyError` names the object it looked for
  (`s3://bucket/prefix/zarr.json`). A prefix `object_store` cannot represent
  (`a//b`, a `.` or `..` segment, a control character) raises `ValueError`
  instead of opening the bucket root, and a name holding a control character
  raises `RuntimeError` naming it. A store at the bucket root with ordinary
  names sends the same requests as before. Checked against a local S3
  emulator, not AWS.
- Opens running at the same time in several threads no longer leave
  xarray's `xarray.coding.times._decode_cf_datetime_dtype` replaced for the
  rest of the process ([#150]). Earlier releases swapped it for their own
  version around each group's decode and put the saved function back
  afterwards; when two decodes overlapped, the second saved the first's
  replacement and put that back last, so every later CF time decode in the
  process, `engine="zarr"` included, used rustytree's inference. With
  default time decoding now passed to xarray as a coder, nothing in xarray
  is replaced; rustytree itself changes no xarray or `warnings` state.
  xarray's own time decoding enters `warnings.catch_warnings()`, which is
  not thread-safe, so overlapping opens in threads can still leave entries
  in `warnings.filters`, on any engine, as before this change. `tests/test_time_decoding.py` opens a tree 96 times from 8
  threads with the interpreter's thread switch interval at 10 us, and
  checks that every attribute of `xarray.coding.times` is the same object
  afterwards and that every tree equals a lone open's; against the earlier
  code it failed on each of 5 runs.
- A literal `group=` is now normalised as `engine="zarr"` normalises it
  (zarr-python's `normalize_path`) ([#170], issue #138). A backslash is a
  separator: `group="a\\b"` opens `/a/b`, where it raised `KeyError`; a
  leading `//` (`group="//a/b"`) opens `/a/b`, where it raised
  `RuntimeError`; a `..` segment raises `ValueError`, where it raised
  `RuntimeError`. Behaviour change: `open_dataset(group=...)` with a `.`
  segment (`"a/./b"`, `"./a"`, `"."`) now raises `ValueError`, as with
  `engine="zarr"`; it opened the group without the `.` before.
  `open_datatree(group="a/./b")` still opens `/a/b`, as xarray's
  `open_datatree` drops the `.` before zarr sees the path. A group made only
  of separators (`"\\"`, `"/\\"`, `"\\\\"`) now opens the root, where it
  raised `KeyError`; on a store with consolidated metadata `engine="zarr"`
  raises `KeyError` for these (and for `"//"` in `open_dataset`) through a
  zarr-python lookup quirk, and rustytree opens the root on purpose. A node
  whose name holds a backslash can no longer be selected with `group=`, as
  with `engine="zarr"`; on a store without consolidated metadata it is still
  in the tree and `group_filter=` still matches it (with consolidated
  metadata it is not in the tree, and a full open raises `KeyError` when a
  nested `a/b` also exists, as before). `group_filter=` is unchanged.
- A `lazy_indexes=True` tree open no longer drops a group's own variable
  named like an ancestor's dimension coordinate ([#171], issue #152). When a
  group held a variable `time` on other dimensions than `("time",)` (a data
  variable, 1-D, 2-D or scalar, or a non-index coordinate) and an ancestor
  had the dimension coordinate `time`, the variable was missing from the
  group with the default `create_default_indexes=True` (and with
  `create_default_indexes=False` when `chunks=` was passed), on a full-tree
  open, a `group_filter` open, and for the groups below the new root of a
  `group=` open, at any depth: the ancestor's `time` already had its
  `LazyIndex` when xarray rebuilt each group from a view in which the
  inherited coordinate hides the group's own. `open_datatree` now leaves
  such a shadowed ancestor coordinate as `engine="zarr"` and a default open
  hold it before xarray's default-index pass: its unread backend variable,
  with no index. Every group has the variables of `engine="zarr"`.
  Behaviour change, in that case only: with `create_default_indexes=True`
  the shadowed coordinate is read at open (the pass gives it a
  `PandasIndex`); with `create_default_indexes=False`, which kept the
  variable before, the shadowed coordinate now has no index instead of an
  unread `LazyIndex`, as with `engine="zarr"`: it stays unread, a selection
  or a dask chunk of it reads only its own range, and the groups below it no
  longer inherit it. Every other coordinate keeps its unread `LazyIndex`; a
  tree without such a clash opens as before. `open_dataset` was not
  affected. `chunks=` at open and a later `map_over_datasets` still drop the
  variable on every engine, `engine="zarr"` included, once the ancestor's
  coordinate is indexed; that is xarray behaviour, documented in
  `docs/usage.md`.
- Groups and arrays whose names start with `__` open as with
  `engine="zarr"` ([#175], #153). zarrs refuses such node paths (the Zarr v3
  specification reserves the prefix), so on a plain store a child of the
  root named so was left out of the tree with no error (unconsolidated),
  and everywhere else the open failed with `RuntimeError: ... invalid node
  path` (consolidated metadata, any deeper node, every icechunk store,
  `group="/__g"`). xarray writes one such name itself: a variable named
  `None` is stored as the array `__values__`, which now reads back as the
  variable `None`, as with `engine="zarr"`, and `drop_variables=[None]`
  drops it, as there. The walk opens these nodes through a store rooted at the
  node and lists children itself (`src/node_location.rs`), with the
  requests zarrs's listing sent: an open of a store without such names
  sends the same requests as before, one by one, and every other path
  reaches zarrs unchanged. A pickled array handle carries the array's own
  path, as before (the state is unchanged); on icechunk, a sharded array
  named so keeps its shard indexes as any other. A directory starting with
  `__` is now read as one with any other name: zarrs skipped it unread (a
  child of the root) or failed the open on it (deeper down). One that holds
  no Zarr node is skipped after three metadata reads (`zarr.json`,
  `.zarray`, `.zgroup`) each time its parent is listed, which a default
  tree open without consolidated metadata does twice (six reads) and
  `open_dataset(group=...)` of the parent once; there are none when the
  parent's consolidated metadata is used. One that holds Zarr v2 metadata
  or a bad `zarr.json` now fails as it does under an ordinary name: with a
  `.zgroup`, a tree open raises the Zarr v2 `NotImplementedError` naming it,
  while `open_dataset` of its parent still opens (a child group is not
  read there); with a `.zarray`, both raise it; with a `zarr.json` that
  does not parse or holds Zarr v2 metadata, both raise a `RuntimeError`.
  `engine="zarr"` ignores the `.zgroup` and `.zarray`, and also fails on
  the bad `zarr.json`.
- The peak-memory tests no longer measure differently depending on whether
  `tests/test_pickle.py` ran first ([#144], issue #142). Starting a
  `dask.distributed` cluster writes `MALLOC_TRIM_THRESHOLD_=65536` and three
  thread counts into the test process's `os.environ`, and every child started
  later inherited them; `wide_chunks` grew about 12 MB after that test and
  about 15 MB alone (12-CPU laptop). The children that measure memory now get
  an environment without `MALLOC_*`, `GLIBC_TUNABLES` and those thread counts,
  and an autouse fixture puts `os.environ` back after every test. Test-only;
  no memory limit changed.
- Two `cargo test` runs at the same time on one machine (two worktrees, or
  agents building side by side) no longer fail at random ([#173], issue #167).
  Eight Rust unit tests created their store under a fixed path in the system
  temp dir (`std::env::temp_dir()`), so one run deleted or recreated the
  other's directory mid-test. Every test now gets its directory from
  `unique_temp_dir` (now in `src/test_support.rs`, with the
  `session_bytes_for_new_repo` fixture), named after the process id and a
  per-process count, whose guard removes the directory when dropped, also when
  the test panics. `clippy.toml` disallows `std::env::temp_dir` outside that
  helper. Test-only.

## [0.6.0] - 2026-12-02

A minor release because two changes can affect existing code:

- Variable-length string variables are returned as numpy `StringDType`
  instead of `object`, as `engine="zarr"` returns them ([#122]). Compare
  values, not dtypes.
- rustytree now links Icechunk 2.4 ([#130]). An `icechunk` session passed to
  rustytree must come from the Python package `icechunk>=2.4.0,<2.5`; a
  session from 2.3 is not readable.

### Added

- Opt-in logging of the requests made by rustytree's own copy of Icechunk
  ([#121], part of #119). Set `RUSTYTREE_LOG` (or, when it is unset or empty,
  `ICECHUNK_LOG`) to a comma-separated list of entries, for example
  `icechunk=debug`, and Icechunk's `tracing` events are printed to stderr:
  `icechunk=debug` shows the repository file, snapshot and manifest fetches,
  and `icechunk=trace` adds chunk fetches. Each entry is a level (`off`,
  `error`, `warn`, `info`, `debug`, `trace`, any case; at most one per value)
  or `target=level` with a Rust path as the target (each target at most
  once); empty entries are skipped, and anything else (an empty target, a
  misspelled level, a bare target, inner whitespace, `EnvFilter`'s span and
  field directives) makes the value invalid, which prints one line naming the
  variable and leaves logging off; the open still succeeds. A target applies
  to itself and its `::` sub-paths only (`aws=trace` does not enable
  `aws_sigv4`); `icechunk` stands for the Icechunk family (`icechunk` and the
  `icechunk_*` crates), `rustytree` is an alias for the library's target
  `_rustytree`, and the longest matching target decides. A bare level
  applies only to those two, so `trace` means `icechunk=trace,rustytree=trace`;
  any other crate (the AWS SDK, the HTTP stack) is logged only when the value
  names it, because those crates can print credentials. The variable is read
  once per process, when the compiled extension is first loaded.
  `RUSTYTREE_LOG=off` silences rustytree while `ICECHUNK_LOG` stays set for
  the Icechunk Python package. With neither variable set nothing is installed
  or printed and opens behave as before. `tracing-subscriber` (already in
  `Cargo.lock`) becomes a direct dependency with its `fmt` feature only; no
  package is added to the lock.
- `rustytree._rustytree.open_datatree` takes a keyword-only `eager_coords`
  argument (default `True`) ([#105]). With `eager_coords=False` the walk no
  longer pre-fetches numeric 1-D self-named coordinates, so they come back
  lazy (no `"data"` key) and are read on demand through their handle;
  `object`-dtype scalars and self-named `object`-dtype coords (vlen `string`)
  are still pre-fetched, and fixed-width string coords are not pre-fetched on
  either setting. This is an internal switch for a later lazy-index feature
  and is not exposed through
  `xr.open_datatree`. Paired with xarray's default index build it costs one
  serial read per coordinate, so it must be used with an index strategy that
  does not read at open. The default behaviour is unchanged.
- Opens of an icechunk session now reuse one live Rust-side session per
  distinct session ([#106]). A process-wide cache keyed by the exact session
  bytes keeps up to 8 sessions, evicting the least recently used. A repeat
  `xr.open_datatree(session.store, engine="rustytree")` and the per-array
  reopen after unpickling a handle then skip the snapshot fetch and reuse warm
  connections and icechunk's asset cache. Sessions with equal bytes share one
  live session; separate `Repository.open` calls of the same snapshot usually
  serialize identically but can differ (for example for a repository with
  several virtual chunk containers), and then each gets its own entry and gains
  nothing; the cache stays bounded at 8 either way. On `s3://nexrad-arco/KLOT`
  a lazy whole-tree reopen drops from 1.4 to 1.7 s to about 0.3 s. Set
  `RUSTYTREE_NO_SESSION_CACHE` (any value) to bypass the cache, and call
  `rustytree.clear_session_cache()` to drop every cached session. Like the
  tokio runtime, cached sessions are not fork-safe.
- Opt-in open-path timing ([#108]). With the environment variable
  `RUSTYTREE_TIMING` set (any value; read once per process), each open prints
  `[rustytree timing] <span>: <seconds>s` lines to stderr for the spans
  `session build` (icechunk `Session` or `session.store` input only),
  `walk (metadata)`, `eager phase` and `marshal`. A line that cannot be
  written (closed or broken stderr) is dropped, so timing never fails an open.
  Unset, nothing is printed and opens behave as before.
- `benchmarks/open_store.py`, a standalone read-only script that times
  repeated `xr.open_datatree(session.store, engine="rustytree")` opens of an
  icechunk store on S3 (default: the public `s3://nexrad-arco/KLOT`), with a
  `default` and a `no-indexes` mode ([#108]). See `benchmarks/README.md`. It
  is not run by CI or `pytest`.
- `lazy_indexes=True` on `xr.open_datatree(engine="rustytree")` and
  `xr.open_dataset(engine="rustytree")` opens without reading the dimension
  coordinates ([#107]). Each dimension coordinate gets a
  `rustytree.LazyIndex` that reads its coordinate the first time an
  operation needs real labels (`.sel`, alignment, `concat`, `.values`), so
  `.sel` keeps working; opening, `repr`, `.isel`, `copy`, `chunk()` and
  pickling read nothing (except an `.isel` with a dask indexer, which reads
  the coordinate once; a selection that keeps nothing reads nothing unless
  it is a dask indexer of unknown length). A positional selection taken
  before the read takes its labels, when first used, from one read of the
  whole coordinate, never from a read of its own range, so after the read
  it has a default open's values, dtype and index type for every dtype and
  decoding option; the cost is that the first use of a slice reads the whole
  coordinate (once). That one read is shared by the Dataset, its copies, the
  index, every selection and every DataTree node that inherits the
  coordinate. Before the read the coordinate reports a dtype predicted from
  metadata, which differs from a default open's where xarray picks the
  decoded dtype from the values (some standard-calendar CF times, and a
  `time_unit` coarser than the values need). The coordinate is a
  real `xarray.IndexVariable` whose data object reads its labels on first
  access, so it is read-only and never chunked by xarray's own rules, as on
  a default open; `assign_coords` replaces it. Read-only labels
  (`ds["x"].values[0] = v` raising `ValueError`) need pandas >= 3, as in
  xarray itself; under pandas 2 that write is accepted on every engine, the
  tests asserting it are skipped, and after such a write through a deep copy
  the copy's index shows the written label on a lazy open but not on a
  default one (`docs/usage.md`). `equals`,
  `dask.base.tokenize`, `load`, `compute` and `xr.load_dataset` read it.
  Vlen (`object`-dtype) string dimension coordinates of up to 4096 values
  and 8 MiB are still pre-fetched by the walk (a larger one stays lazy and
  reports the `StringDType` its read produces, as `engine="zarr"` does), and
  on a tree open a child group that stores its own copy of
  an ancestor's dimension coordinate still has both copies read at open (by
  DataTree's parent/child alignment check). Known limitation: xarray keys
  alignment on the index type, so a lazily indexed object joins with a
  `PandasIndex`-indexed one only when the labels are equal (otherwise
  `AlignmentError: conflicting indexes`), `reindex` to new labels raises the
  same error, `xr.concat` with a `PandasIndex`-indexed object first raises
  `AttributeError`, and `Dataset.identical` is `False` against a default
  open; `rustytree.to_pandas_indexes` converts back. The default
  (`lazy_indexes=False`) is unchanged.
- `benchmarks/synthetic_tree.py`, a script that writes a local store with the
  layout of `s3://nexrad-arco/KLOT` (a Zarr v3 directory, an Icechunk
  repository, or both; 185 groups by default) for timing the Python side of
  an open without the network ([#124]). See `benchmarks/README.md`. It is not
  run by CI or `pytest`.

### Changed

- Variable-length string variables (Zarr v3 `string`) are now declared as
  numpy 2's `StringDType`, with `encoding["dtype"]` set to it, and stay lazy,
  as with `engine="zarr"` on xarray 2026.9 ([#122], part of #119). They were
  declared `object` and read at open: the walk pre-fetched string scalars and
  self-named string coordinates, and when `cftime` was importable xarray's
  check for cftime dates read the first element of every other one. A default
  open now returns `StringDType` (not `object`) for them, with values, attrs
  and dtype equal to `engine="zarr"` on `open_datatree` and `open_dataset`,
  with and without `lazy_indexes` and `chunks`. No chunk of one is read at
  open, except a self-named 1-D one on a default open, which its index
  needs; with `lazy_indexes=True` none is. Fixed-width strings and `bytes`
  are unchanged.
- `drop_variables` is applied before the walk's pre-fetch ([#122]): a dropped
  variable is never fetched. With `group_filter`, the pre-fetch now also skips
  every group the filter leaves out; the walk's conservative prune kept some
  of those (all of them for a relative pattern or one with `?` or `[`) and
  fetched their coordinates for nothing. A literal `group=` already walked
  only its subtree. The private `_rustytree.open_datatree` takes a new
  keyword-only `drop_variables` (a list of names). A one-shot iterable (a
  generator, `iter(list)`, `map`) given as `drop_variables` now drops its
  names in every group of an `open_datatree`, as the same names in a list
  do; `engine="zarr"` and earlier releases drop them only in the first
  group, because the iterator is used up by then.
- The minimum supported xarray is now 2026.9.0, up from 2024.10 ([#100]).
  xarray 2026.9.0 handles an empty fancy index (`isel(n=[])`, all-False
  masks) at `IndexingSupport.BASIC`, so `engine="rustytree"` now matches
  `engine="zarr"` for those selections. `test_empty_fancy_index_matches_zarr_engine`
  was an expected failure tracking that divergence and is now a normal test.
- Comments and docs about the eager pre-fetch and the KLOT example now match
  the code and the store ([#112]). The `tests/test_eager_fetch.py` docstring
  says CF time-likes stay lazy, the KLOT headline numbers say they were
  measured on a 107-node tree (185 nodes as of 2026-11-29), and the
  credentials table in `docs/usage.md` uses words instead of emoji. No
  behaviour change.
- `docs/usage.md` has a new section, "Dask and `chunks`" ([#114]). It
  recommends opening without `chunks`, explains why `chunks={}` is expensive
  at open on a store with very many small chunks along one dimension (with
  the KLOT measurements of 2026-11-30), and gives two ways to use dask safely:
  `.chunk()` on a selection, or `chunks={"<dim>": N}` at open. The
  `chunks={}` example in "Distributed compute" now points to it. No behaviour
  change.
- Zarr v2 metadata that the walk reaches is now detected and refused
  ([#116]). A bare Zarr v2 store (a v2 group of arrays) that used to open
  now raises `NotImplementedError` at open, as does an
  xarray-written v2 dataset (which used to fail with a `ValueError` about
  conflicting `dim_0` sizes) and a v2 group or array under a v3 root once the
  walk reaches it. The message uses the `zarr_format=2` guard's wording,
  names the offending path and points to `engine="zarr"`. The vanilla walk
  checks the metadata variant zarrs already read for every group it opens and
  every array it lists, so a v3 store makes no extra request. The keyword
  guard and the icechunk path are unchanged.
- A positional selection with a step other than 1 on a lazily read variable
  now fetches only the chunks that hold a selected position ([#120], issue
  #118). It used to read the whole unit-step range from the first to the
  last selected position and apply the step in memory, so on a store with
  one chunk per position along the stepped axis it decoded every chunk in
  the gaps: `isel(vcp_time=slice(20000, 22016, 24))` on KLOT decoded 1,993
  scans (about 10.5 GB) to return 84. The values are the same. Each fetched
  chunk's selected elements are copied into an output the size of the
  selection, so peak memory is the result plus the chunks in flight instead
  of the covering range; a negative step is read as its positive
  counterpart and reversed as a view. When the chunks are longer than the
  step, the same chunks are fetched as before. `ZarrsArrayHandle.read_subset`
  takes an optional `steps` argument, one positive step per dimension; a
  call without it reads exactly as before.
- With `lazy_indexes=True`, `open_datatree` now builds each group's Dataset
  with its `LazyIndex` objects already in place ([#124], part of #119). It
  used to build the Dataset through xarray's `StoreBackendEntrypoint` and
  then attach the indexes with `Dataset.assign_coords`, which copies and
  merges the whole Dataset once per group. The lazy path now repeats that
  entrypoint's steps (`decode_cf_variables`, the data/coordinate split, the
  `Dataset` constructor, the closer and the encoding) and gives the indexes
  to the constructor. Measured on a local 185-group store shaped like
  `s3://nexrad-arco/KLOT`: about 0.07 s less per open, first and repeat; on
  KLOT itself the Python part of a repeat open went from 0.52 s to 0.43 s
  (medians). The tree is the same as before for every decoding option, with
  one difference: each group now keeps its store's closer exactly as on a
  default open, where before only the groups without a dimension coordinate
  kept it (the merged root of a literal `group=` subtree open has none, in
  either mode, as before). rustytree's store closer does nothing, so closing
  a tree behaves as before. Default opens and `open_dataset` are unchanged.
- `docs/usage.md` (*Lazy indexes*) now recommends passing xarray's
  `create_default_indexes=False` together with `lazy_indexes=True`
  ([#127], part of #119). With lazy indexes every dimension coordinate is
  already indexed, so xarray's default-index pass changes nothing but still
  rebuilds every group; skipping it gives the same tree. Measured on
  `s3://nexrad-arco/KLOT`: a repeat open takes 0.40 s instead of 0.54 s. The
  section also says why not to pass it without `lazy_indexes=True`: no
  dimension coordinate is indexed, child groups no longer inherit their
  ancestors' coordinates, and the coordinates are still read at open. No
  behaviour change.
- An open no longer imports `dask.array`, and a `lazy_indexes=True` open
  imports no dask at all ([#125], part of #119). The pre-fetched values of a
  default open now reach xarray inside xarray's own `NumpyIndexingAdapter`, so
  xarray no longer asks whether they are dask arrays, which imported
  `dask.array` on the first open of a process. The metadata-only CF time dtype
  decode hands xarray its two synthesised values behind `__array__` alone, so
  it no longer imports `dask`; a `lazy_indexes=True` open has not imported
  `dask.array` since #122, but still imported `dask` there. A default open
  still imports `dask` (not `dask.array`): xarray's default-index pass
  converts every dimension coordinate with `to_numpy`, which asks whether
  it is a dask collection. The import is moved, not removed:
  xarray's own checks import `dask` at the first read of a coordinate and
  `dask.array` at the first label-based selection. The same metadata-only
  decode now runs once per process for each `(dtype, units, calendar,
  use_cftime, time_unit)` instead of once per time variable, kept in a cache
  of at most 256 entries, and only when it gives `datetime64` from a reference
  date with a four-digit year; anything else, including every case where
  xarray warns (a padded reference year, a fallback to cftime dates) or fails,
  is decoded on every call as before. Results are unchanged. Measured on a
  local 185-group store shaped like KLOT: first opens about 0.13 s (default)
  and 0.07 s (`lazy_indexes=True`) faster, repeat opens 0.02 to 0.03 s
  faster.
- `open_datatree` now builds the tree it hands to xarray with one copy of
  each node ([#126], part of #119). It went through xarray's
  `datatree_from_dict_with_io_cleanup`, whose `DataTree.from_dict` makes
  each node from its Dataset and then attaches a second shallow copy of it.
  The backend now makes each node once and attaches it to its parent through
  the public `DataTree.children` setter, from the root down, so each node is
  still checked for alignment against its ancestors once and children keep
  their order. On any error, and for a group list that lacks a parent (the
  walk never produces one), it builds the tree with xarray's helper
  instead, so a misaligned group raises `from_dict`'s own `ValueError`,
  naming the same group as before even when several are misaligned, and
  every group's Dataset is closed once, as before.
  Closing the tree closes each group's store once, as before. Results are
  unchanged. Measured on a local 185-group store shaped like KLOT: about
  0.03 s less per repeat open, in both modes.
- Bump the pinned `icechunk` from 2.3.1 to 2.4.1 and `zarrs_icechunk` from
  0.6 to 0.7 (which requires `icechunk ~2.4.0`) ([#130]). The Python pin in
  the `dev` extra moves to `icechunk>=2.4.0,<2.5` so the Python and Rust
  icechunk keep sharing a minor; `typetag` stays at `=0.2.22` (icechunk 2.4.1
  still accepts it) and the MSRV stays at 1.95. No Rust source changed.
  icechunk-python's `PythonCredentialsFetcher` (`icechunk-python/src/config.rs`)
  is byte-identical between 2.3.1 and 2.4.1, so the credential-fetcher shim
  is unchanged. icechunk 2.4 requires newer AWS SDK crates (`aws-config`
  1.8 → 1.13, `aws-sigv4` 1.4 → 1.6, `aws-sdk-s3` 1.131 → 1.163), which
  print the session token of a signed request and an ECS/EKS container
  authorization token as a length only where the older ones printed the
  values; with every AWS and HTTP crate named at `trace` neither value
  appears in rustytree's output any more, while custom header values and the
  access key id still do. The two logging controls that expected the raw
  values now check the redacted event and that the value is absent
  (`test_naming_a_crate_prints_its_events`,
  `test_naming_aws_config_prints_the_container_token_event`), and
  `docs/usage.md` and the `src/logging.rs` module docs describe the new
  behaviour. Version references are updated in the README support table,
  `docs/usage.md` and `docs/architecture.md`.
  Verified: `cargo test --locked --no-default-features` (108/108) and the
  full `pytest` suite (1829 passed, 186 skipped, of which 182 need `cftime`
  and the rest local KTWX data or arraylake) against a `maturin develop`
  build linked to icechunk-python 2.4.1 on Python 3.12, including the
  network-gated anonymous-S3 smoke (`RUSTYTREE_S3_SMOKE=1`), plus the
  arraylake refreshable-credentials smoke (`RUSTYTREE_ARRAYLAKE_SMOKE=1`,
  arraylake 1.10.0).

### Fixed

- `group_filter` patterns with a `.` segment now match as
  `PurePosixPath.match` does ([#122]). `group_filter="/a/./b"` returned only
  `/`, because the walk took `.` as a literal group name and pruned `/a/b`;
  `.` segments are now dropped, as Python drops them.
- A positional selection with a step other than 1 on a lazily read variable
  now returns data instead of raising `NotImplementedError` ([#111]). This
  covers `isel(t=slice(None, None, 2))`, `thin` and `ds.v[::2]`, on a default
  and on a `chunks={}` open, and the values match `engine="zarr"`. The read
  covers the unit-step range from the first to the last selected position,
  then the step is applied in memory. An empty stepped selection fetches no
  chunk.

- On an icechunk store, a read that touches a chunk that was never written
  now returns the array's fill value, as `engine="zarr"` does, instead of
  raising `zarrs read failed: chunk cannot be find for key ...` ([#117],
  issue #66). It raised wherever a read covered part of an unwritten chunk,
  which meant every read reaching the last chunk of a dimension whose length
  is not a multiple of its chunk length; a 1-D self-named coordinate with
  such a chunk made the open itself raise. Reads, and the walk's eager
  pre-fetch, now read every chunk the selection touches whole (one request
  each, the same chunks as before) and copy only its overlap with the
  selection, in contiguous runs, into a buffer the size of the selection; a
  chunk that was never written is skipped and its part keeps the fill value.
  A selection made of whole chunks inside the array is still decoded straight
  into the output. Peak memory is the selection plus the chunks being decoded
  at once, as before. The run-wise copy replaces the element-by-element
  `slice_nd` (issue #69). For an uncompressed or sharded chunk on a ragged
  edge the whole stored chunk is now fetched rather than its in-bounds part,
  and a whole-array read of an array ragged along a trailing axis takes about
  15 % longer on a local store. Vanilla Zarr stores return the same values as
  before.
- A loaded tree pickles again on every store and open mode ([#129], part of
  #119). Each Dataset's closer, which xarray also keeps on every DataTree
  node, was a method bound to the group's store adapter, so pickling a tree
  pickled that adapter with all its array handles. Since [#124] every group
  of a `lazy_indexes=True` open keeps that closer, so
  `xr.open_datatree(local_store, engine="rustytree", lazy_indexes=True).load()`
  then `pickle.dumps` raised `ValueError: rustytree: this array is not
  picklable`, where it used to work. The closer is now a plain module-level
  function that does nothing, as the old one did (rustytree opens nothing a
  group would have to release). This also fixes a loaded tree from a default
  open of a local store, which never pickled, and an Icechunk tree no longer
  carries every array handle a second time in its pickle (a loaded lazy tree
  of a three-group store: 5,463 bytes before, 1,919 after). An unloaded tree
  of a local store still raises the same error, from its lazy arrays.

### Security

- Bump the locked `rustls` from 0.23.45 to 0.23.46 (lockfile only), fixing
  GHSA-c8m5-c952-6cm4 (medium: session `Debug` formatting exposes TLS master
  secrets and resumption PSKs), GHSA-w44r-93j7-qv28 (low: an unauthenticated
  ServerHello can downgrade later ClientHellos to a classical X25519 share),
  GHSA-h2v8-394m-p7vv (low: Brotli certificate decompression can allocate up
  to 1 GiB before authentication) and GHSA-vp88-798v-h67f (low: ECH rejection
  can expose buffered application data) ([#115]). No other package moves.

## [0.5.3] - 2026-11-16

### Added

- Python 3.14 wheels ([#93]). The release matrix now builds CPython 3.14
  wheels alongside 3.12 and 3.13 for all three platforms (manylinux x86_64,
  manylinux aarch64, macOS arm64), CI runs the `pytest` job on 3.14 as well
  as 3.12, and the package carries the `Programming Language :: Python ::
  3.14` classifier. Previously `pip install rustytree-xarray` on 3.14 fell
  back to a source build, which needs a Rust toolchain at the crate's MSRV.

### Changed

- Rename two underscore-prefixed Rust items to satisfy clippy's
  `used_underscore_items` lint under Rust 1.100 ([#93]): the `#[pymodule]`
  function is now `rustytree` and the pickle reconstructor is
  `reopen_array_handle`. Both keep their Python-visible names through
  `#[pymodule(name = "_rustytree")]` and
  `#[pyfunction(name = "_reopen_array_handle")]`, so the import path
  `rustytree._rustytree` and existing `ZarrsArrayHandle` pickles are
  unaffected.
- Lockfile-only bumps from the Dependabot `cargo-minor` group ([#92]):
  `tokio` 1.53.2 → 1.54.1 and `serde_json` 1.0.151 → 1.0.154.
- Bump the pinned `icechunk` from 2.3.0 to 2.3.1 ([#94]). A patch bump within
  the 2.3 minor: no serialized struct changed between 2.3.0 and 2.3.1
  (including icechunk-python's `PythonCredentialsFetcher`), so `Session`
  bytes stay compatible with icechunk-python 2.3.0 and 2.3.1 and the
  `icechunk>=2.3.0,<2.4` Python pin is unchanged. icechunk 2.3.1 drops
  `aws-sdk-s3`'s legacy TLS stack, so the lockfile no longer carries
  `rustls` 0.21 / `rustls-webpki` 0.101.7 / `hyper` 0.14 (the unpatched
  chain noted under 0.5.2); `rustls` stays at 0.23.45. Comments that
  repeated the exact pin now point at `Cargo.toml`, and stale version
  references are corrected in the README support table (icechunk row),
  `docs/usage.md`, `docs/architecture.md`, `docs/release-process.md` (wheel
  tag, native aarch64 build, sdist package name) and the
  `bundle_from_session_bytes` doc comment. Verified: `cargo test --locked
  --no-default-features` (60/60) and the full `pytest` suite (202 passed, 4
  skipped for tests needing local KTWX data or live S3/arraylake access, 1
  pre-existing xfail, which passes under xarray 2026.9.0) against a `maturin develop` build linked to
  icechunk-python 2.3.1 on Python 3.12 and 3.14, plus the network-gated
  anonymous-S3 smoke (`RUSTYTREE_S3_SMOKE=1`). The arraylake
  refreshable-credentials smoke (`RUSTYTREE_ARRAYLAKE_SMOKE=1`) was not run.

### Fixed

- Release workflow: build the macOS arm64 wheels on `macos-15` ([#96]).
  GitHub no longer provisions the `macos-14` runner image ("The
  configuration 'macos-14-arm64-us-default' is not supported"), which
  cancelled all three macOS wheel cells in the pre-tag dry run and would
  have blocked the release and PyPI publish jobs.

## [0.5.2] - 2026-10-14

### Security

- Bump the locked `rustls` from 0.23.40 to 0.23.45 (lockfile only), fixing
  GHSA-2mjx-qc3c-rqvc (TLS 1.3 handshake messages accepted across encryption
  level boundaries, affects `>= 0.23.13, < 0.23.45`) ([#90]). Brings
  `rustls-webpki` 0.103.15 and `aws-lc-rs` 1.18.2 along. The legacy
  `rustls` 0.21 / `rustls-webpki` 0.101.7 chain is unchanged: it comes from
  `aws-sdk-s3`'s default `rustls` feature (via icechunk's S3 backend), which
  a downstream crate cannot disable, and 0.101.x has no patched release.

### Changed

- Bump the pinned `icechunk` from 2.2.2 to 2.3.0 and `zarrs_icechunk` from
  0.5 to 0.6 (which requires `icechunk ~2.3.0`) ([#88]). icechunk 2.3 replaces
  `Repository::open(config, storage, credentials)` with a builder
  (`Repository::open(storage).execute()`); the builder's defaults (no config
  override, no virtual-chunk credentials) match the arguments rustytree passed
  before, so behaviour is unchanged. The `dev` extra and CI now require
  `icechunk>=2.3.0,<2.4` so the Python and Rust icechunk keep sharing a minor;
  CI now installs the `dev` extra straight from `pyproject.toml` instead of
  re-listing its pins, so the Python pin lives in one place.
  `typetag` stays at `=0.2.22` (icechunk 2.3.0 still accepts it). MSRV
  (`rust-version`) rises from 1.91.1 to 1.95, which icechunk 2.3.0 and
  `zarrs_icechunk` 0.6 require. Two new Rust tests cover
  `open_local_icechunk` directly (open a freshly created repo; clear error
  when no repo exists). Verified: `cargo test --locked --no-default-features`
  (60/60) and the full `pytest` suite with the opt-in S3 and arraylake
  refreshable-credentials smoke tests enabled (204 passed, 2 skipped because
  the local KTWX repo is missing, 1 xpassed) against a `maturin develop`
  build linked to icechunk-python 2.3.0. A repo written by icechunk-python
  2.2.2 also reads correctly with the 2.3 build.

## [0.5.1] - 2026-09-21

### Changed

- Bump the pinned `icechunk` from 2.1.0 to 2.2.2 ([#82]). rustytree links the
  `icechunk` Rust crate and round-trips sessions through
  `Session::{as,from}_bytes` using plain (positional, not named-field) msgpack
  encoding, so a struct field added anywhere ahead of the end of the encoded
  type shifts every field after it. Between 2.1.x and 2.2.x, icechunk's
  `RepositoryConfig` gained `max_concurrent_decodes`, inserted before
  `caching` rather than appended — exactly the kind of change that breaks
  cross-version `Session` bytes. The `dev` extra and CI now require
  `icechunk>=2.2.0,<2.3` so the Python and Rust icechunk versions keep
  sharing a minor. `typetag` stays at `=0.2.22` (icechunk 2.2.2 still
  requires it, so the `py_credentials` `inventory` registry keeps matching
  icechunk-python's), and icechunk-python's `PythonCredentialsFetcher` shape
  is unchanged, so no `py_credentials.rs` code change was needed — only its
  version-referencing doc comment. Verified: `cargo test --locked
  --no-default-features` (58/58) and the full `pytest` suite (202 passed, 4
  skipped for tests needing live S3/arraylake access, 1 pre-existing xfail)
  against a `maturin develop` build linked to real icechunk-python 2.2.2,
  covering real `Session` byte round-trips (`test_open_via_session_bytes`,
  the ancestor-merge session tests) and the dask-distributed pickle path
  (`test_distributed_compute_matches_threaded`).

## [0.5.0] - 2026-07-26

### Added

- Eager-fetch small `object`-dtype (vlen `string`) scalars and self-named
  1-D coords during the walk's Phase C ([#77]). `xr.open_datatree(engine=
  "rustytree")` was paying one serial lazy read per `object`-dtype variable
  at open time — xarray's `_contains_datetime_like_objects` samples every
  such variable to rule out `cftime.datetime`, independent of the existing
  CF-time-like/dim-coord triggers Phase C already covers. Extends the walk's
  parallel pre-fetch to cover this case (bounded by a 4096-element count cap
  and an 8 MiB total-byte-size cap, since per-element size is unbounded for
  strings unlike the existing fixed-width numeric cap), and adds the
  matching `object` → declared-read-dtype cast on the eager path in
  `backend.py` (mirroring the lazy path's existing cast from #71). Scoped to
  scalars and self-named 1-D coords only, so an ordinary small string data
  variable doesn't lose its dask laziness just because it's small. Verified
  on the live `s3://nexrad-arco/KLOT` store: ~48% faster `open_datatree`
  (8.223s → 4.241s mean over 4 trials), 42 serial lazy reads eliminated.

### Changed

- Routine dependency and CI-action bumps via Dependabot ([#72], [#74],
  [#75], [#76]). Cargo: `quinn-proto` 0.11.14 → 0.11.16 ([#72]); cargo-minor
  group — `tokio` 1.53.0 → 1.53.1, `thiserror` 2.0.18 → 2.0.19, `async-trait`
  0.1.89 → 0.1.91, `serde` 1.0.228 → 1.0.229, `zarrs_storage` 0.4.4 → 0.4.5,
  `serde_json` 1.0.150 → 1.0.151 ([#75]); `zarrs_object_store` 0.6.2 → 0.7.0
  ([#76]). CI: `actions/setup-python` 6 → 7 ([#74]).

## [0.4.0] - 2026-07-24

### Added

- Dependabot dependency automation ([#56]). A `.github/dependabot.yml` opens
  weekly grouped version-update PRs for three ecosystems — `cargo`, `pip`
  (pyproject), and `github-actions` — plus repo-level vulnerability alerts and
  Dependabot security updates for CVE-triggered PRs. Nothing auto-merges; every
  PR is reviewed by hand. `icechunk`/`typetag` (FFI lockstep) and `ruff` (also
  pinned in `ci.yml`) are intentionally ignored and stay manual, coordinated
  bumps.

### Changed

- Bump `zarrs` 0.22 → 0.23 ([#60]). A breaking upstream release: `DataType`
  became a newtype over `Arc<dyn DataTypeTraits>` rather than an enum, so the
  shared `for_each_supported_dtype!` dispatch is now an
  `is::<Float64DataType>()` chain against the marker types in
  `zarrs::array::data_type`. `ArraySubset` moved from the removed
  `zarrs::array_subset` module into `zarrs::array`, and
  `async_retrieve_array_subset_elements::<T>` (deprecated in 0.23, already
  deleted upstream for 0.24) became `async_retrieve_array_subset::<Vec<T>>`.
  The supported-dtype set, the read path, and the storage stack are otherwise
  unchanged — `zarrs_storage` still resolves to a single 0.4.x, so
  `zarrs_object_store` and `zarrs_icechunk` needed no bump and the icechunk
  FFI lockstep is untouched.
  - Fixes a dtype string that 0.23 would have silently corrupted: the walk
    built `VarMeta::dtype` via `format!("{}", array.data_type())`, and 0.23's
    `Display` renders *both* Zarr spellings when they differ (`float64` →
    `"float64 / <f8"`), which `numpy.dtype()` rejects. Both walk sites now
    route through `zarrs_dtype_to_numpy_str`, the same canonical mapper the
    array handle already used.
  - `zarrs_dtype_to_numpy_str` now reads the dtype's Zarr V3 name (identical
    to the NumPy name for all thirteen dtypes we can name; pinned by a new
    unit test) instead of maintaining a parallel hand-written table. The one
    exception is `bytes`, reported as `object` to match zarr-python —
    `np.dtype("bytes")` is `|S0`, which would mislabel a variable-length
    binary array rather than fail. Dtypes we can neither read nor safely
    rename (`string`, `numpy.datetime64`, `r32`, …) still surface as a
    `TypeError` from `np.dtype()` at open, as before.

- CI: bump GitHub Actions off the deprecated Node 20 runtime ([#55], fixes #54).
  `actions/checkout` v4 → v5, `actions/setup-python` v5 → v6,
  `actions/upload-artifact` v4 → v6, `actions/download-artifact` v4 → v7 — the
  lowest major of each that runs on Node 24 (verified via each tag's
  `runs.using`; the artifact actions only moved to Node 24 at v6/v7, so a naïve
  bump to v5 would still have been Node 20). No workflow behaviour change.

- Raise the NumPy floor `numpy>=1.24` → `numpy>=2.0` ([#71]). Variable-length
  `string` arrays are surfaced as numpy 2's variable-width `StringDType`
  (`np.dtype("T")`), which did not exist before 2.0. rustytree's other pins
  (`zarr>=3`, recent `xarray`) already track numpy 2, so this only makes an
  existing expectation explicit.

- Routine dependency and CI-action bumps via Dependabot ([#57], [#58], [#59],
  [#64]) — the first batch after the automation ([#56]) landed. Cargo: `tokio`
  1.52.3 → 1.53.0, `futures` 0.3.32 → 0.3.33, `zarrs_storage` 0.4.3 → 0.4.4
  ([#64]); `chrono` 0.4.44 → 0.4.45, `zarrs_icechunk` 0.5.0 → 0.5.1 ([#59]);
  `cmov` 0.5.3 → 0.5.4 ([#57]). CI actions ([#58]): `actions/checkout` 5 → 7,
  `astral-sh/setup-uv` 4 → 7, `actions/upload-artifact` 6 → 7, and
  `actions/download-artifact` 7 → 8 — superseding the v5/v6/v7 pins the [#55]
  entry above describes.

### Fixed

- Zarr v3 string arrays now open and read instead of crashing ([#71], fixes
  #70). Both v3 string flavours failed before: a variable-length `string` array
  raised `TypeError: data type 'string' not understood` (its name reached
  `np.dtype()` unmapped), and a `fixed_length_utf32` array (numpy `<U…`,
  xarray's default `str` encoding) raised `NotImplementedError` at read. This
  became a production regression when raw2zarr's FM301 retrofit added
  `sweep_mode`/`prt_mode`/`follow_mode` as vlen-`string` scalars to the KLOT
  eager store and the Serbian OSN stores, forcing consumers to fall back to the
  slower `engine="zarr"`. rustytree now mirrors `engine="zarr"` for both
  flavours — `xr.testing.assert_identical` holds against it for all
  valid-Unicode content (2-D chunking, interior NULs, non-BMP code points,
  empty strings, and unwritten-chunk fill values all included):
  - **vlen `string`** is *declared* `object` but its values *materialise* as
    numpy-2 `StringDType`. That declared/read split is exactly what
    `engine="zarr"` produces: xarray's CF-decode flattens a
    `StringDType`-declared variable's values back to `object`, so declaring
    `object` up-front is the only way to keep `StringDType` values. The `numpy`
    crate can only build `object` arrays across the FFI boundary, so the read
    returns `object` and `RustyBackendArray` casts to the dtype the new
    `ZarrsArrayHandle.read_dtype` reports.
  - **`fixed_length_utf32`** → fixed-width `<U{n}` (`n` code points). zarrs 0.23
    opens this dtype (0.22 could not); rustytree decodes the native-endian
    UTF-32 to `str` and builds the `<U` array. One documented divergence: lone
    surrogate code points (U+D800–U+DFFF, malformed Unicode) are dropped rather
    than preserved, because the decode goes through Rust `char`.
  - `slice_nd`'s bound relaxed from `T: Copy` to `T: Clone` so the same slicer
    serves the `String` buffers; zero-cost for the numeric arms.

- An empty selection no longer returns a stray element or panics ([#68], fixes
  #65). `isel(time=slice(1, 1))` and friends returned one bogus element whenever
  the offset was not a multiple of the chunk size, and raised
  `pyo3_runtime.PanicException` when the selection sat at the end of a ragged
  final chunk (e.g. `slice(13, 13)` on a shape-13 array with chunks of 4).
  Raggedness was needed only for the panic — the wrong length happened on any
  non-chunk-aligned offset, including on arrays whose shape divides evenly.
  `slice_nd`'s walk was a do-while that pushed an element before it could test
  the bounds; it is now driven by the output element count, so an empty request
  runs zero iterations and totality is structural rather than a guard. The panic
  mattered beyond the wrong length: `PanicException` derives from
  `BaseException`, so it passed straight through ordinary `except Exception:`
  handlers. Empty selections also short-circuit before the chunk-alignment step
  now, so they no longer pull a chunk off the network to return nothing.

- A reversed slice is empty rather than an error ([#68]). `v.isel(n=slice(5, 3))`
  and `v[5:3]` raised `ValueError: start 5 > stop 3`, where numpy, pandas and
  `engine="zarr"` all return an empty array. `slice.indices()` reports a reversed
  slice faithfully as `(5, 3, 1)`, and that pair reached `read_subset` unchanged;
  the Python adapter now normalises it. `read_subset` keeps its stricter
  `start <= stop` contract, so a genuinely malformed range still raises.

- Tests: the two opt-in KTWX smoke tests now skip when the directory exists but
  holds no icechunk repository ([#60]). The guard tested `KTWX_PATH.exists()`,
  so an empty leftover directory failed the guard's purpose and the tests
  errored with `KeyError: group / not found in store` instead of skipping. The
  shared `ktwx_repo_available()` helper in `tests/conftest.py` now mirrors
  rustytree's own detector (`looks_like_icechunk_repo`): a `repo` manifest file
  plus a `snapshots/` directory.

### Security

- Bump `pyo3` and `numpy` 0.28 → 0.29 ([#61]) to fix a **high**-severity
  out-of-bounds read in PyO3's `PyIterator` `nth`/`nth_back` (RUSTSEC/GHSA)
  plus a medium-severity missing `Sync` bound on `PyCFunction::new_closure`.
  A clean bump — no source changes; the pyo3/numpy majors move in lockstep.
  (Surfaced by the newly-enabled Dependabot security alerts.)

## [0.3.0] - 2026-07-04

### Added

- `group_filter` keyword for `open_datatree` ([#49]). An
  `fnmatch`-style glob matched against every group path — only matching groups
  (plus their ancestors and the root, so the tree stays connected) are loaded.
  Mirrors xarray PR [pydata/xarray#11302](https://github.com/pydata/xarray/pull/11302):
  matching follows `PurePosixPath.match` (right-anchored), so
  `group_filter="*/sweep_0"` opens the lowest sweep of every volume, and group
  names that literally contain glob metacharacters are reachable via character-
  class escapes (`[*]`, `[?]`, `[[]`). Mutually exclusive with `group`. The Rust
  walk prunes non-matching subtrees up front (conservative prefix predicate);
  Python's `_filter_by_glob` remains the source of truth. `open_dataset` rejects
  `group_filter` (a single Dataset has no defined target for a multi-match glob).

- Docs: a "Distributed compute (`dask.distributed` / Coiled)" section in
  `docs/usage.md` ([#46]) covering the requirements for a remote cluster
  (`spawn` workers, matching `rustytree` + `icechunk` in the worker environment)
  and — mirroring icechunk's own guidance — how to avoid shipping secrets to
  workers: use `from_env` / `refreshable` / `anonymous` credentials (secret-free
  in the task graph) rather than `static` keys. Verified end-to-end that a
  `from_env` session opened via rustytree pickles with no secret in the graph and
  still computes on a distributed cluster.

- Picklable array handles for `dask.distributed` ([#44], fixes #44).
  DataArrays opened with `engine="rustytree"` could not be computed under a
  `dask.distributed` cluster — `.compute()` failed while distributed pickled
  the task graph, because each lazy chunk held a native
  `ZarrsArrayHandle` that raised `TypeError: cannot pickle
  'rustytree._rustytree.ZarrsArrayHandle' object`. `ZarrsArrayHandle` now
  implements `__reduce__`: for stores opened via an icechunk `Session` (both
  local-filesystem and remote S3, the cases in #44) the handle carries the
  session's own `as_bytes()` msgpack plus the array path, and a worker revives
  it via icechunk's `Session::from_bytes` + `Array::async_open`. This mirrors
  icechunk exactly — rustytree adds **no** credential handling of its own, so
  credential exposure is precisely icechunk's: `from_env` / `anonymous` sessions
  carry no secret into the task graph, while **static** credentials (and a
  refreshable session's scattered `initial` creds) are embedded in the session
  bytes and travel to every worker in the pickled graph — the same as
  distributing an icechunk Session directly. Opening through an icechunk Session
  with `from_env` / `anonymous` / `refreshable` credentials is the recommended
  distributed pattern. Workers must use the `spawn` start-method (the
  `dask.distributed` default); rustytree's tokio runtime is not fork-safe, so
  fork-based multiprocessing after opening a store is unsupported. Vanilla
  `s3://` / local Zarr stores are not yet picklable (no icechunk Session to
  mirror) and now raise a clear, actionable error at pickle time instead of the
  opaque default. New `tests/test_pickle.py` covers the pickle round-trip
  (including deeply-nested arrays and multi-hop re-pickling), the not-picklable
  and corrupt-state error paths, and an opt-in `distributed`-marked
  `LocalCluster` compute.

- `numcodecs.zlib` codec support ([#41], fixes #42). Enables the `zlib`
  feature on the `zarrs` dependency so rustytree can decode arrays whose
  codec pipeline uses the non-standard `numcodecs.`-namespace codecs
  zarr-python writes — e.g. the public `earthmover-public/goes-16`
  arraylake dataset (and the ismip6 icechunk store reported in #42, where
  enabling it gave a ~10× speedup over `engine="zarr"`), which chain
  `bytes → numcodecs.shuffle → numcodecs.zlib`. zarrs's `zlib` codec is
  documented byte-compatible
  with zarr-python's; `numcodecs.shuffle` is always compiled, and
  `gzip` / `blosc` / `zstd` / `crc32c` already come from zarrs's
  default features. Verified bit-for-bit against zarr-python on a
  GOES-16 `CMI_C01` slice. New non-gated `tests/test_codecs.py` writes
  the shuffle+zlib pipeline to a local store and checks the decode
  round-trips.

### Changed

- CI now runs `ruff check` and `ruff format --check` in a dedicated `lint` job,
  and `ruff` is pinned (`>=0.15.8,<0.16`) in the `dev` extra so local and CI
  formatting agree ([#50], fixes #48). Previously CI installed `ruff` but never
  invoked it, so lint/format drift accumulated silently on `main`; this normalises
  the drifted files (`backend.py`, `conftest.py`, `test_backend_entrypoint.py`,
  `test_codecs.py`, `klot_demo.ipynb`) in one no-logic-change pass and gates
  against recurrence. No runtime behaviour change.

- **Breaking:** `group=` is now exact-path only and no longer auto-detects glob
  patterns ([#49]). Previously a `group=` value containing `*`, `?`, or `[`
  silently switched to glob filtering; that overloaded behaviour is removed in
  favour of the explicit `group_filter=` (see Added). This aligns with the final
  design of xarray PR [pydata/xarray#11302](https://github.com/pydata/xarray/pull/11302),
  which rejected the ambiguous overloaded form because group names may legitimately
  contain glob metacharacters. Migrate `open_datatree(group="*/sweep_0")` to
  `open_datatree(group_filter="*/sweep_0")`; `group` and `group_filter` are
  mutually exclusive (passing both raises `ValueError`). A `group=` value with
  glob characters is now looked up as a literal path.

- Docs: tidy the `notebooks/klot_demo.ipynb` demo — trim WHAT-narrating comments
  and add an `xradar` prerequisite note ([#47]). No code change.

- Bump the pinned `icechunk` from 2.0.5 to 2.1.0 ([#46]). rustytree links the
  `icechunk` Rust crate and round-trips sessions through
  `Session::{as,from}_bytes`, so it can only open stores whose on-disk format
  matches its pinned icechunk — 2.0.5 could not open repositories written by
  icechunk 2.0.6+, failing in `Repository::open` with "the repository doesn't
  exist" even though the store was present and the credentials valid. Bumping to
  2.1.0 restores access to current icechunk stores; `typetag` moves to `=0.2.22`
  to keep sharing icechunk's `inventory` credential-fetcher registry (the #41
  `py_credentials` shim). The `dev` extra and CI now require
  `icechunk>=2.1.0,<2.2` so the Python and Rust icechunk versions share a minor —
  the msgpack session-bytes format is coupled across the FFI boundary, and a skew
  is exactly what produced the "repository doesn't exist" failure. No rustytree
  source changes were needed (the API surface is unchanged). Verified end-to-end
  against a real credentialed AWS S3 icechunk 2.0.6 store: parity with
  `engine="zarr"`, pickle round-trip, and a distributed `LocalCluster` compute
  whose workers reopen the store from the pickled session.

### Fixed

- Unified the missing-group error type across backends ([#52], fixes #51).
  A literal `group=` path that doesn't exist now raises `KeyError` on both
  vanilla Zarr and icechunk stores — previously vanilla raised `RuntimeError`
  (from the Rust walk) while icechunk raised `KeyError`, so callers couldn't
  `except` one type. The Rust walk now maps zarrs' `GroupCreateError::MissingMetadata`
  to `RustytreeError::NotFound` (→ `PyKeyError`); genuine storage/IO/corruption
  errors still surface as `RuntimeError`.

- `open_dataset` and `open_datatree` now validate the `group`/`group_filter`
  pair consistently ([#52]). Passing both to `open_dataset` raises the same
  `ValueError` (mutually exclusive) as `open_datatree` instead of a
  `NotImplementedError`; the shared validator (renamed
  `_check_group_filter_mutex` → `_validate_group_filter` since it also rejects
  an empty `group_filter`) runs first on both entry points.

- Docs and the `klot_demo` notebook still used the removed glob-`group=`
  form (`group="*/sweep_0"`) that [#49] turned into a literal-path lookup —
  the examples would now raise instead of filtering. Migrated `README.md`,
  `docs/usage.md`, and `notebooks/klot_demo.ipynb` to `group_filter=`
  ([#50]).

- Spurious `SerializationWarning: variable '...' has multiple fill values`
  and silently-broken masking for stores whose `_FillValue` is written in
  raw Zarr wire form ([#43]). Some virtual/icechunk stores (e.g. the
  source.coop ISMIP6 dataset) carry `_FillValue` as a base64-encoded
  string (`'AAAAgB2vFUQ='`) alongside a numeric `missing_value`; xarray's
  CF mask coder saw two distinct sentinels for the same value and warned,
  and the base64 string masked nothing (a float array never equals a
  `str`), so masking quietly fell back to `missing_value` alone.
  `_RustyDataStore.get_variables` now mirrors xarray's zarr backend
  (`ZarrStore.open_store_variable`): a base64 `str`/`bytes` `_FillValue`
  is decoded to a numeric sentinel via `FillValueCoder.decode`, while an
  already-numeric fill is left untouched. Verified byte-for-byte against
  `engine="zarr"` on the ISMIP6 store (warnings 28 → 0, identical
  `_FillValue` encoding and masking). Non-numeric list/tuple wire forms
  (e.g. a complex `[real, imag]` fill) have no decoder branch and pass
  through unchanged rather than raising. Network-free regression tests
  cover the base64 decode, numeric pass-through, and list pass-through.

- Open arraylake / Earthmover icechunk sessions ([#41], fixes #40).
  `xr.open_datatree(session.store, engine="rustytree")` raised
  `ValueError: icechunk session: unknown error: unknown variant
  PythonCredentialsFetcher, there are no variants` for sessions
  created via arraylake. Such sessions store S3 credentials as
  `Refreshable(Arc<dyn S3CredentialsFetcher>)` whose concrete fetcher
  is `#[typetag::serde]`-registered only inside icechunk-python's
  cdylib; rustytree links the vanilla `icechunk` crate, whose fetcher
  registry is empty, so `Session::from_bytes` couldn't resolve the tag.
  `xr.open_zarr` is unaffected because it uses the live in-process
  store and never round-trips through bytes. New `src/py_credentials.rs`
  re-registers `PythonCredentialsFetcher` (S3 / GCS / Azure) inside
  rustytree's cdylib, mirroring icechunk-python's `get()`: serve the
  scattered `initial` static credentials while fresh, else acquire the
  GIL and re-run the embedded pickled credential callable to refresh —
  so the common case and `scatter_initial_credentials=False` /
  mid-walk credential expiry all keep working. `typetag` is pinned
  `=0.2.21` to share icechunk's `inventory` registry. A Python-side
  friendly error (`_rust_open_or_explain` in `backend.py`) is a safety
  net for a future icechunk-python that renames the fetcher. CI now
  builds tests with `--no-default-features` so PyO3 links libpython:
  the inventory-retained fetcher impls reference `Python::attach`, so
  their libpython symbols can no longer be dead-code-eliminated from
  the test binary.

## [0.2.1] - 2026-05-23

### Fixed

- Compatibility with icechunk 2.0.5: pin Rust-side `icechunk` crate to
  `=2.0.5` and bump Python-side floor to `>=2.0.5`. Fixes #37.
  The `Session::from_bytes` msgpack format changed between 2.0.4 and
  2.0.5; the 0.2.0 wheel (built against 2.0.4) could not deserialise
  session bytes produced by icechunk-python 2.0.5.

## [0.2.0] - 2026-05-08

### Changed

- `include_ancestor_coords=True` against an icechunk Session/Store now
  serialises the session snapshot exactly once, instead of once per
  ancestor. Fixes #34 — addresses the audit finding from #33 that
  each `self.open_dataset(...)` call in the ancestor-merge loop was
  re-running `session.as_bytes()`. `_to_rust_source` short-circuits
  on `bytes` input, and `open_datatree` threads its already-serialised
  `source` through the loop. Behaviour-only refactor; measured saving
  is small (~8 µs per depth-2 call against local KLOT, snapshot
  size 600 B), so this is mostly a code-hygiene fix.

### Added

- `include_ancestor_coords=True` (default) on
  `xr.open_datatree(..., engine="rustytree", group=...)` for literal
  group paths. Promotes ancestor group datasets into the new root so
  `latitude`/`longitude`/`altitude` (and any other ancestor-level
  coords/vars) are present after a subtree open — matches what users
  get from a full-tree open + slice with
  `inherit="all_coords"`. Glob mode (`group="*/sweep_0"`) is unchanged
  (already correct via `_filter_by_glob`). Set to `False` to keep the
  pre-flag orphaned-subtree behavior.

- Logo + README header. New `assets/logo.png` (transparent icon) and a
  light/dark banner pair (`assets/logo-banner-{light,dark}.png` plus
  SVG sources). README replaces the `# rustytree` heading with a
  `<picture>` tag that auto-switches between light and dark variants
  via `prefers-color-scheme`. Palette aligns with the AtmoScale brand
  (cyan `#00D4FF`, deep navy `#0F1724`) with rust-orange tip accents
  on the chunked-cube tree icon. All text passes WCAG AAA on its
  intended background.

- Status badges in the README: CI status, PyPI version, supported
  Python versions, and license — all clickable to the relevant page.

### Fixed

- Accept `zarr_format` and `consolidated` kwargs in
  `xr.open_datatree(..., engine="rustytree")` and
  `xr.open_dataset(..., engine="rustytree")`. Previously the entrypoint
  raised `TypeError: unexpected keyword argument` because the kwargs
  weren't declared. They're now declared on both methods and validated:
  v3-implying values (`zarr_format=3` / `None`, `consolidated=False` /
  `None`) pass through silently; v2-implying values (`zarr_format=2`
  or any non-3 int, `consolidated=True`) raise
  `NotImplementedError` pointing the user at `engine="zarr"`. rustytree
  currently supports Zarr v3 only; the icechunk snapshot plays the
  consolidated-metadata role for icechunk repos.

## [0.1.0] - 2026-05-05

First tagged release. The engine is end-to-end usable against
icechunk + vanilla Zarr v3 stores via
`xr.open_datatree(engine="rustytree")` and
`xr.open_dataset(engine="rustytree")`, with the per-PR breakdown
below.

### Added

- Tag-driven release workflow ([#27]).
  `.github/workflows/release.yml` builds wheels (manylinux x86_64 +
  manylinux aarch64 + macOS arm64, CPython 3.12 + 3.13) plus an
  sdist via `PyO3/maturin-action`, then attaches everything to a
  GitHub Release on `vX.Y.Z` tag push. `workflow_dispatch` runs
  the same matrix without cutting a release. PyPI publishing is
  gated behind a documented flip-on (trusted publishing).
  `docs/release-process.md` rewritten to describe the workflow,
  cut-a-release flow, hotfix branching, and yank/release-edit
  guidance.

- Glob `group=` filter for `open_datatree` ([#23], [#25]).
  `xr.open_datatree(session.store, engine="rustytree",
  group="/*/sweep_0")` returns a DataTree filtered to matches
  plus their ancestors, mirroring xarray PR #11302's
  `PurePosixPath.match` semantics. [#23] implemented post-walk
  Python filtering; [#25] pushed a conservative prefix predicate
  (`src/glob.rs`) into the Rust walk to prune subtrees that
  can't match — `~2.4 s → ~1.4 s (~1.8×)` on KLOT. The
  predicate handles `*` patterns natively and falls back to
  "no prune" for `?` / `[` (Python post-filter still applies
  them correctly). Globs in `open_dataset` raise
  `NotImplementedError` (single-Dataset return shape can't
  accommodate multi-match).

- Non-recursive walk for `open_dataset(group=literal)` ([#22]).
  Single-Dataset opens skip walking siblings/descendants:
  `xr.open_dataset(session.store, engine="rustytree",
  group="/VCP-12/sweep_0")` lands at ~1.3 s vs ~2.0 s full-tree
  (~1.7× on KLOT). `walk_recursive` and both walkers gain a
  `recursive: bool` parameter; vanilla skips `discover_paths`,
  icechunk filters the snapshot to root + immediate-array
  children. Glob patterns still walk recursively (the glob
  pre-discovery prune in [#25] covers those).

- `Variable.encoding["chunks"]` and `["preferred_chunks"]` ([#16]).
  Every `Variable` produced by the entrypoint now carries the on-disk
  chunk shape on `encoding`, so `xr.open_datatree(..., chunks={})`
  produces dask arrays with the correct chunk grid (multi-chunk along
  chunked dims) rather than a single big chunk per array. New
  `ZarrsArrayHandle.chunks` getter (Rust) exposes the chunk shape via
  `array.chunk_shape(&[0; N])`. New `tests/test_chunks.py` (4 tests)
  verifies handle-side chunks, encoding round-trip, end-to-end
  `chunks={}` correctness on a fixture with non-trivial chunking, and
  values round-trip via dask `.compute()`.

- `RustytreeBackendEntrypoint.open_datatree` + `open_dataset` end-to-end
  ([#15]). The headline `xr.open_datatree(URL, engine="rustytree", ...)`
  API now returns a real `xr.DataTree` instead of raising
  `NotImplementedError`. Validated against `s3://nexrad-arco/KLOT`
  (107 groups, anonymous icechunk, cold-cache release build):
  **2,071 ms** rustytree vs 47,608 ms `engine="zarr"` → **23×**
  end-to-end speedup, with full structural + value parity checked
  across all 107 nodes. CF decoding (`decode_times`, `mask_and_scale`,
  `decode_coords`, etc.), pandas indexes (`.sel(vcp_time="...")`
  works), and scalar/1-D coord values all match `engine="zarr"`.
  Three structural pieces close the gap:
  1. **Parallel eager fanout for self-named dim coords** (eager-
     fetch step in `src/walk.rs`). After the existing discover +
     open phases, the walk
     identifies `var.dims == [var.name]` 1-D coords across every node,
     fan-outs `array.async_retrieve_array_subset_elements::<T>` via
     `try_join_all` against the same tokio runtime + 32-permit
     semaphore, and stuffs the results into a new
     `EagerElements` enum on `VarMeta`. xarray's
     `_maybe_create_default_indexes` post-pass then finds resident
     numpy data instead of triggering N×serial RTTs through our lazy
     backend. Skips coords > 1 M elements (size cap). New
     `src/dtype_dispatch.rs` module exports a
     `for_each_supported_dtype!` macro shared between `read_subset`
     and the eager fanout to avoid 11-arm drift.
  2. **Metadata-only datetime dtype inference** (Python monkey-patch
     in `_metadata_only_datetime_dtype`). xarray's
     `_decode_cf_datetime_dtype` peeks `arr[0]` and `arr[-1]` per CF
     time variable to call `decode_cf_datetime(example, units, ...)`
     and return `result.dtype`. We swap the function for the duration
     of `decode_cf_variables`: synthesise `np.array([0, 0])` with the
     variable's int dtype, run the same `decode_cf_datetime` call, and
     return the resulting dtype — same answer, no chunk read. Falls
     back to the original peeking implementation on exception so
     malformed-units error reporting stays accurate. Defensively
     guarded — if xarray ever moves/renames the function (e.g. when
     PR #11304 lands upstream), the patch becomes a no-op rather than
     raising. To be removed once rustytree's xarray floor moves past
     PR #11304.
  3. **Sparse-chunk handling in `read_subset`** (`src/array.rs`).
     zarrs's `async_retrieve_chunk_subset_opt` slow-path bypasses the
     `fill_value` fallback when a chunk doesn't exist in storage —
     critical for icechunk arrays where chunks are sparse. Workaround:
     align every read request to chunk-grid boundaries, which forces
     zarrs's per-chunk fast path (`async_retrieve_chunk_opt`) that
     does handle missing chunks. Slice the chunk-aligned result down
     to the requested range via a new `slice_nd` helper.

  Other entrypoint plumbing: re-roots the returned `DataTree` at the
  `group=` argument to match xarray's subtree contract; `open_dataset`
  delegates to `open_datatree` and pulls `tree.dataset`. Six new
  `tests/test_eager_fetch.py` tests cover the predicate, data
  round-trip, oversized fallback, and end-to-end "no extra reads via
  the lazy backend" assertion. Nine new `tests/test_backend_entrypoint.py`
  tests verify parity vs `engine="zarr"` on the tiny + multilevel +
  icechunk fixtures using `xr.testing.assert_identical`.

- Lazy `ZarrsArrayHandle` + `RustyBackendArray` for chunk reads ([#14]):
  every var dict produced by `_rustytree.open_datatree(...)` now carries
  a `"handle"` key holding a `ZarrsArrayHandle` PyO3 class. The handle
  wraps the already-opened `zarrs::Array` (no extra opens — the walk
  was already opening every array to populate `VarMeta`) and exposes
  `shape`, `dtype` (NumPy-canonical string), and
  `read_subset(ranges) -> numpy.ndarray` that runs
  `runtime.block_on(array.async_retrieve_array_subset_elements::<T>(...))`
  with the GIL released via `Python::detach`. Dispatch covers `bool`,
  `int{8,16,32,64}`, `uint{8,16,32,64}`, and `float{32,64}`; less
  common dtypes raise `NotImplementedError` naming what's missing.
  New `python/rustytree/_array.py` defines `RustyBackendArray(BackendArray)`
  using `xarray.core.indexing.explicit_indexing_adapter` at
  `IndexingSupport.BASIC`, translating xarray-shaped indexers into
  `(start, stop)` ranges per axis (with axis-squeeze for integer
  indexers, including negative ones). Cargo: `numpy = "0.28"` to back
  the `PyArray1::from_vec` zero-copy handoff. New `tests/test_lazy.py`
  (11 tests) covers handle presence, shape/dtype round-trip, full-array
  reads matching `xr.open_zarr`, basic slicing, integer indexing,
  negative indexing, and the unsupported-dtype error path.

- Recursive multi-node walk ([#12]): `_rustytree.open_datatree` now
  returns a Python `dict[str, NodeData]` keyed by absolute group path
  rather than a single root `NodeData`. The walk discovers every
  descendant group beneath the requested root with `try_join_all` over
  sibling subtrees (a recursive async function pinned via `Box::pin`),
  then fans out per-group metadata fetches with a second `try_join_all`.
  A `tokio::sync::Semaphore` (default 32 permits, exposed as the
  `max_concurrency=` kwarg) caps in-flight `Group::async_open` calls so
  cold-cache object-store walks don't open more sockets than the client
  can pipeline. Results are pre-order so `xr.DataTree.from_dict`
  consumers see parents before children. Collapses the per-group
  `Repository::open` + per-group PyO3 boundary crossing that previously
  forced callers to loop in Python — one `Repository::open` covers the
  whole walk. Validated against the local KLOT-xradar icechunk repo
  (12 groups): 81.5 ms recursive walk vs 213.3 ms `xr.open_datatree(...,
  engine="zarr")` warm-cache → **2.62×**. Validated against
  `s3://nexrad-arco/KLOT` (107 groups, anon, cold-cache): 1.56 s
  recursive walk vs 50.4 s xarray → **32.4×**. New `multilevel_zarr_store`
  pytest fixture (4 groups, 3 levels) plus 6 new tests in
  `tests/test_walk.py` covering all-groups discovery, per-node
  variables, attrs round-trip, subtree-rooted walks, and
  `max_concurrency=` kwarg plumbing.

- icechunk-on-S3 ([#11]): `_rustytree.open_datatree` opens icechunk
  repositories that live on S3 (e.g. the public `s3://nexrad-arco/KLOT`).
  A single HEAD on `<prefix>/repo` distinguishes icechunk vs vanilla
  layouts; icechunk paths route through `icechunk::storage::new_s3_storage`
  + `Repository::open` + `readonly_session(BranchTipRef)` →
  `AsyncIcechunkStore`. Same `storage_options` keys as the vanilla path
  (`region`, `endpoint`, `access_key_id`, `secret_access_key`,
  `session_token`, `allow_http`, `skip_signature` / `anon`); icechunk's
  `S3Options` and `S3Credentials` are constructed from them. Network-
  gated pytest smoke `test_open_nexrad_arco_klot_anon_s3` (opt-in via
  `RUSTYTREE_S3_SMOKE=1`). Validated end-to-end against the real
  `s3://nexrad-arco/KLOT` (107 groups; root opens in ~760 ms). _The
  `s3://` URL icechunk dispatch was subsequently removed in [#16] —
  see Changed below._

- S3 support for vanilla Zarr v3 ([#10]): `_rustytree.open_datatree`
  accepts `s3://bucket` and `s3://bucket/prefix` URLs, building the store
  via `object_store::aws::AmazonS3Builder` (wrapped in
  `zarrs_object_store::AsyncObjectStore`). New `storage_options=` kwarg
  threads fsspec/xarray-style credentials through (`region`, `endpoint`,
  `access_key_id`, `secret_access_key`, `session_token`, `allow_http`,
  `skip_signature` / `anon`). Unknown keys are rejected so typos surface
  as a clear `ValueError`. New module `src/url.rs` parses the input into
  a `StoreSpec` enum so future schemes (`gs://`, `az://`, `http(s)://`)
  can be added without touching the dispatch site. Cargo:
  `zarrs_object_store` gains the `aws` feature. 9 new cargo unit tests
  for URL parsing + 4 new pytest tests for the dispatch.

- icechunk dispatch on local filesystem ([#9]): `_rustytree.open_datatree`
  auto-detects an on-disk icechunk repository (presence of a `repo`
  manifest file + `snapshots/` directory) and routes through
  `icechunk::Repository::open` + `readonly_session(BranchTipRef(branch))`,
  wrapping the resulting session as `zarrs_icechunk::AsyncIcechunkStore`.
  Vanilla Zarr v3 directories continue to go through `zarrs_object_store`.
  New `branch=` kwarg defaults to `"main"`. Same `NodeData` shape comes
  back from either path. New module `src/icechunk_store.rs`. Cargo deps:
  `icechunk = "2"`, `zarrs_icechunk = "0.5"`. 6 new pytest tests in
  `tests/test_icechunk.py` against a local icechunk fixture, plus a
  KTWX-repo smoke test that skips when the repo isn't present locally.

- Async metadata walk for a single Zarr v3 group on local filesystem ([#7]):
  `src/store.rs` builds an `AsyncReadableListableStorage` from a path via
  `zarrs_object_store` + `LocalFileSystem`. `src/walk.rs::open_single`
  opens the group, lists its child arrays, captures dims/dtype/shape/attrs,
  and returns a `NodeData`. `_rustytree.open_datatree(path, *, group=None)`
  is wired end-to-end and returns a Python dict
  `{"path", "attrs", "vars": [{"name", "dims", "dtype", "shape", "attrs"}]}`.
  `file://` URLs accepted; other URL schemes (s3://, gs://, …) raise
  `NotImplementedError` with a clear message. 8 new pytest tests against
  a synthetic 2-array Zarr v3 fixture (`tests/test_walk.py`).

- Async runtime + error scaffolding ([#6]): `src/runtime.rs` exposes a
  process-global `tokio` multi-threaded runtime via `OnceLock`;
  `src/error.rs` defines `RustytreeError` (thiserror enum) with a
  `From<RustytreeError> for PyErr` mapping each variant to the right
  Python exception (`OSError`, `KeyError`, `ValueError`, `RuntimeError`).

- CI workflow ([#5]): `.github/workflows/ci.yml` runs `cargo fmt`,
  `cargo clippy -D warnings`, `cargo test`, `maturin develop`, and
  `pytest` against Python 3.12 on every push to `main` and every pull
  request.

- `CHANGELOG.md`, `README.md`, and `docs/` folder ([#4]):
  `architecture.md`, `usage.md`, `contributing.md`, `release-process.md`.

- Project scaffold ([#1]): maturin-built PyO3 cdylib registered as an
  xarray backend; `xr.open_datatree(engine="rustytree")` resolves to a
  stub raising `NotImplementedError` until the walk is implemented.
  9-test pytest suite locking the plugin-discovery contract. Cargo
  `[lints.clippy]` policy: `pedantic = warn`, `perf = deny`,
  `unwrap_used = warn`.

### Changed

- Distribution name on PyPI is `rustytree-xarray` (atmoscale org).
  The canonical `rustytree` is blocked by an unrelated dormant
  package (`rusty-tree`, last released 2022); PyPI's name
  normalisation collapses `-`/`_`/case so the bare name isn't
  available without a PEP 541 reclaim. The import name stays
  `rustytree` everywhere — `import rustytree`,
  `engine="rustytree"`, the Python package directory, the Rust
  crate. Only `pip install` changes.

- Switch the manylinux aarch64 wheel cell to `ubuntu-24.04-arm`
  (native AWS Graviton runner, free for public repos) instead of
  cross-compiling via QEMU on `ubuntu-latest`. The QEMU path failed
  in `ring`'s build script (its pre-generated ARM assembly bails
  if the C preprocessor doesn't define `__ARM_ARCH`, which the
  manylinux cross-gcc doesn't). Native build sidesteps the issue
  and is ~3× faster wall-time.

- Enable PyPI trusted publishing in the release workflow. The
  `pypi-publish` job runs on every `vX.Y.Z` tag push after the
  wheel + sdist matrix completes, using GitHub OIDC against the
  `atmoscale/rustytree-xarray` trusted publisher and the `pypi`
  environment (deployment-tag rule `v*.*.*`). No long-lived API
  tokens.

- Project license switched from `AGPL-3.0-or-later` to `Apache-2.0`
  for the v0.1.0 release. The previous AGPL choice (set in [#5])
  is replaced wholesale; the `LICENSE` file is the standard Apache
  License 2.0 text, and `Cargo.toml` / `pyproject.toml` license
  fields and classifiers are updated to match. Apache-2.0 is the
  conventional license in the scientific-Python and Rust
  communities (xarray, zarr, numpy, polars, tokio, hyper) and
  removes the network-use compliance burden the AGPL imposed for
  hosted-service users. README License section trimmed to a
  one-line reference.

- Documentation refresh for release prep ([#26], [#20]). README
  adds a concrete "Example" section with the full icechunk + KLOT
  walkthrough, plus examples for non-recursive single-Dataset
  open and the glob radar workflow. Quick start collapses to
  `uv sync --extra dev` (one command — replaces the previous
  `uv venv` + `uv pip install` + `maturin develop` flow).
  `docs/usage.md` full rewrite — drops the stale
  `NotImplementedError` claim (true at PR #11; not since PR #15)
  and documents the actual surface: input shapes, glob vs literal
  `group=`, lazy reads, typed error table, performance digest.
  `docs/architecture.md` staleness pass + new "Glob filtering"
  section. `notebooks/README.md` removed (consolidated into the
  main README).

- Refactor per-node Dataset construction via `_RustyDataStore`
  shim ([#21]). Inline `decode_cf_variables` + manual data/coord
  split replaced by a thin `AbstractDataStore` adapter delegated
  to xarray's `StoreBackendEntrypoint.open_dataset`. Net -23
  lines in `backend.py`; inherits `set_close` and group-level
  `encoding` plumbing for free, future-proof against new CF
  decode kwargs xarray adds.

- icechunk snapshot fast-path for metadata walk ([#19]).
  `walk_recursive` is now a dispatcher: for icechunk inputs it routes
  to a new `walk_icechunk_session_snapshot` that reads
  `Session::list_nodes(...)` (in-memory snapshot tree, no I/O after
  the user-side `Repository::open`) and projects each `NodeSnapshot`
  into `NodeData` / `VarMeta` directly. zarrs's `Array` objects are
  constructed via `Array::new_with_metadata` (synchronous, no I/O)
  using the `user_data` payload from the snapshot, parallelised
  across parent groups via `spawn_blocking + try_join_all` so
  per-array codec/chunk-grid construction overlaps. Vanilla Zarr v3
  inputs continue to use the existing zarrs-based walker.

  Profiled on `s3://nexrad-arco/KLOT` (107 groups + 1300 arrays,
  cold-cache, release):

  ```
              before #19    after #19
  metadata walk:  ~1500 ms     356 ms   (-76%)
  eager_phase:    ~1170 ms    ~1170 ms   (unchanged — separate bottleneck)
  python decode:   455 ms      455 ms
  TOTAL:          ~2100 ms    ~2000 ms
  ```

  Refactor surface:
  - `IcechunkBundle { session, store }` replaces the bare
    `AsyncReadableListableStorage` for icechunk inputs — both handles
    needed (session for the fast-path metadata walk, store for lazy
    chunk reads).
  - `WalkSource::{Icechunk, Vanilla}` enum gates the walker dispatch.
  - `bundle_from_session_bytes` replaces the old
    `store_from_session_bytes`; same FFI shape, returns the bundle.
  - All 66 existing tests pass unchanged (parity with the old
    walker is byte-identical from a `NodeData`/`VarMeta` standpoint).

- PR #17 audit-driven cleanup ([#18]): three small follow-ups
  surfaced by retrospectively running the audit chain against the
  merged PR #17 diff. None block correctness; bundled here so the
  full-development-path audit workflow stays honest.
  - Drop redundant `bytes(... .as_bytes())` wrap in
    `_to_rust_source` — `PySession.as_bytes()` already returns
    `bytes`; the outer wrap was dead code.
  - Add typed `RustytreeError::IcechunkSession(SessionError)`
    variant (`#[from]` from `icechunk::session::SessionError`).
    `store_from_session_bytes` now propagates with `?` instead of
    formatting through `RustytreeError::Other(String)`. Maps to
    `ValueError` on the Python side (caller-supplied bytes were
    bad), grouped with `InvalidInput` to keep the existing
    contract.
  - New `tests/test_to_rust_source.py` (7 tests) exercises every
    input shape: `icechunk.Session`, `icechunk.IcechunkStore`, str,
    `pathlib.Path`, an arbitrary object that fall-back-coerces via
    `str(...)`, and the path where `icechunk` isn't importable. Plus
    a Rust unit test (`display_icechunk_session_wraps_underlying`)
    confirming the typed error variant carries the underlying
    `SessionError` and renders with the `"icechunk session: "`
    prefix.

- **Breaking**: drop the `s3://` URL icechunk dispatch ([#16]).
  `xr.open_datatree("s3://bucket/prefix", engine="rustytree")` no
  longer auto-detects icechunk repos — users must construct the
  icechunk `Session` themselves and pass `session.store`. This
  matches xarray's stock `engine="zarr"` interface exactly and gives
  users full control over branch / credentials / cache config (which
  the URL dispatch hard-coded). Migration:
  ```python
  # before
  dt = xr.open_datatree(
      "s3://nexrad-arco/KLOT", engine="rustytree",
      storage_options={"region": "us-east-1", "anon": True},
  )
  # after
  import icechunk
  storage = icechunk.s3_storage(
      bucket="nexrad-arco", prefix="KLOT",
      region="us-east-1", anonymous=True,
  )
  repo = icechunk.Repository.open(storage)
  session = repo.readonly_session("main")
  dt = xr.open_datatree(session.store, engine="rustytree")
  ```
  Local-FS path strings (`/path/to/repo`) still work for both
  vanilla Zarr v3 and icechunk (auto-detected via the
  `<root>/repo` + `<root>/snapshots/` heuristic). `s3://` URLs
  still work for **vanilla Zarr v3** stores. Cross-extension
  Session unwrap goes via `PySession.as_bytes()` →
  `icechunk::session::Session::from_bytes` (msgpack); both crates
  link the same `icechunk = "2"` so the format matches. Wall time on
  `s3://nexrad-arco/KLOT` (107 groups, anonymous, cold-cache,
  release build): **2.6 s** via the new path
  (`Repository.open` ~300 ms user-side + 2.3 s rustytree). The
  `tokio::join!` parallel-probe optimization ([#13]) is removed
  along with the URL dispatch — pinpointed dead code now that
  `s3_is_icechunk` no longer runs.

- Pipeline the S3 icechunk-vs-vanilla probe with `Repository::open`
  ([#13]): the auto-detect HEAD on `<prefix>/repo` previously ran
  sequentially before the icechunk open, paying a full TLS + DNS + TCP
  handshake (~260 ms cold-cache against AWS) on top of the actual repo
  open (~302 ms). They now run concurrently via `tokio::join!`; if the
  probe rules out icechunk we drop the in-flight icechunk open and fall
  back to vanilla. Wall = max(probe, icechunk_open) instead of probe +
  icechunk_open. Cold-cache profile against `s3://nexrad-arco/KLOT`
  (107 groups, release build): **843 ms → 563 ms (33% faster)**.
  Vanilla S3 stores pay one wasted icechunk open whose error is
  discarded — acceptable cost for preserving the auto-detect contract.
  _Subsequently removed in [#16] along with the `s3://` URL icechunk
  dispatch._

- CI speedup ([#8]): the "install dev extras" step previously ran
  `uv pip install -e ".[dev]"`, which rebuilt the cdylib on top of the
  `maturin develop` step, doubling the per-matrix-cell build time. The
  step now installs the `[dev]` deps directly (`pytest`, `pytest-cov`,
  `zarr>=3.0`, `ruff`) so `maturin develop` is the only build. ~80s
  saved per cell.

- Dependency additions ([#7]): `zarrs = "0.22"` (with `async`),
  `zarrs_storage = "0.4"` (with `async`), `zarrs_object_store = "0.6"`
  (with `fs`), `serde_json = "1"`. icechunk + remote `object_store`
  backends remain deferred to the icechunk-dispatch PR.

- Dependency bump + Cargo features restructured ([#6]): `pyo3` 0.22 →
  0.28 — removes the `unsafe_op_in_unsafe_fn = "allow"` workaround that
  PyO3 0.22 needed under edition 2024. Adds `tokio` (rt-multi-thread +
  sync), `futures`, and `thiserror` to support the upcoming hierarchy
  walk. `extension-module` is now a named feature (default-on) instead
  of being hard-coded into the `pyo3` dep — lets `cargo test` reuse
  the same wheel-style link configuration the runtime uses, so unit
  tests don't need `LD_LIBRARY_PATH`.

- Python floor raised + initial license set ([#5]):
  `requires-python` `>=3.10` → `>=3.12` to match `zarr>=3.0`'s
  upstream Python requirement (3.0.x and 3.1.x versions are yanked or
  require Python ≥ 3.11; 3.2.0 requires 3.12). Classifiers updated;
  Python 3.10 / 3.11 entries removed. Initial project license set to
  `AGPL-3.0-or-later` (subsequently swapped to `Apache-2.0` for the
  v0.1.0 release — see License entry above).

- Toolchain bumped ([#3]): `rust-version` 1.75 → 1.91.1, `edition`
  2021 → 2024 (matches `icechunk`'s MSRV ahead of the next milestone).

### Fixed

- Missing literal `group=` raises rather than returning empty
  ([#25]). `xr.open_datatree(session.store, group="VCP/sweep_0")`
  (typo'd path on icechunk) silently returned an empty tree —
  `Session::list_nodes(missing)` returns an empty iterator (vanilla
  raises via `Group::async_open`). Now raises `KeyError` for
  literal paths; globs remain exempt (empty match is valid for
  them per PR #11302).

- Glob pattern `parse` collapses `//` runs ([#25]). A pattern
  with consecutive slashes (`/foo//bar`) previously created an
  empty literal segment that nothing could match → false
  negative on the Rust prune (silent data-loss).
  `PurePosixPath` coalesces `//`; the parse now does too.

- Normalize literal `group=` paths to absolute ([#24]).
  `xr.open_dataset(URL, engine="rustytree",
  group="VCP-12/sweep_0")` was raising `ValueError: invalid
  input: icechunk: invalid root path: path must start with a /
  character`. Pre-existing bug — icechunk's path validator
  strictly requires a leading slash; xarray's convention is
  absolute paths but users commonly drop the slash. New
  `_normalize_literal_group` helper called at both entrypoints,
  routing literal paths through `pathlib.PurePosixPath` so it
  also collapses `//` runs and strips trailing `/`. Globs are
  intentionally not normalized — relative-vs-absolute glob
  semantics differ in `PurePosixPath.match`.

[Unreleased]: https://github.com/AtmoScale/rustytree/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/AtmoScale/rustytree/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/AtmoScale/rustytree/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/AtmoScale/rustytree/compare/v0.5.3...v0.6.0
[0.5.3]: https://github.com/AtmoScale/rustytree/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/AtmoScale/rustytree/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/AtmoScale/rustytree/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/AtmoScale/rustytree/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/AtmoScale/rustytree/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/AtmoScale/rustytree/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/AtmoScale/rustytree/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/AtmoScale/rustytree/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/AtmoScale/rustytree/releases/tag/v0.1.0
[#1]: https://github.com/AtmoScale/rustytree/pull/1
[#3]: https://github.com/AtmoScale/rustytree/pull/3
[#4]: https://github.com/AtmoScale/rustytree/pull/4
[#5]: https://github.com/AtmoScale/rustytree/pull/5
[#6]: https://github.com/AtmoScale/rustytree/pull/6
[#7]: https://github.com/AtmoScale/rustytree/pull/7
[#8]: https://github.com/AtmoScale/rustytree/pull/8
[#9]: https://github.com/AtmoScale/rustytree/pull/9
[#10]: https://github.com/AtmoScale/rustytree/pull/10
[#11]: https://github.com/AtmoScale/rustytree/pull/11
[#12]: https://github.com/AtmoScale/rustytree/pull/12
[#13]: https://github.com/AtmoScale/rustytree/pull/13
[#14]: https://github.com/AtmoScale/rustytree/pull/14
[#15]: https://github.com/AtmoScale/rustytree/pull/15
[#16]: https://github.com/AtmoScale/rustytree/pull/16
[#18]: https://github.com/AtmoScale/rustytree/pull/18
[#19]: https://github.com/AtmoScale/rustytree/pull/19
[#20]: https://github.com/AtmoScale/rustytree/pull/20
[#21]: https://github.com/AtmoScale/rustytree/pull/21
[#22]: https://github.com/AtmoScale/rustytree/pull/22
[#23]: https://github.com/AtmoScale/rustytree/pull/23
[#24]: https://github.com/AtmoScale/rustytree/pull/24
[#25]: https://github.com/AtmoScale/rustytree/pull/25
[#26]: https://github.com/AtmoScale/rustytree/pull/26
[#27]: https://github.com/AtmoScale/rustytree/pull/27
[#41]: https://github.com/AtmoScale/rustytree/pull/41
[#43]: https://github.com/AtmoScale/rustytree/pull/43
[#44]: https://github.com/AtmoScale/rustytree/pull/44
[#46]: https://github.com/AtmoScale/rustytree/pull/46
[#47]: https://github.com/AtmoScale/rustytree/pull/47
[#49]: https://github.com/AtmoScale/rustytree/pull/49
[#50]: https://github.com/AtmoScale/rustytree/pull/50
[#52]: https://github.com/AtmoScale/rustytree/pull/52
[#55]: https://github.com/AtmoScale/rustytree/pull/55
[#56]: https://github.com/AtmoScale/rustytree/pull/56
[#57]: https://github.com/AtmoScale/rustytree/pull/57
[#58]: https://github.com/AtmoScale/rustytree/pull/58
[#59]: https://github.com/AtmoScale/rustytree/pull/59
[#60]: https://github.com/AtmoScale/rustytree/pull/60
[#61]: https://github.com/AtmoScale/rustytree/pull/61
[#64]: https://github.com/AtmoScale/rustytree/pull/64
[#68]: https://github.com/AtmoScale/rustytree/pull/68
[#71]: https://github.com/AtmoScale/rustytree/pull/71
[#72]: https://github.com/AtmoScale/rustytree/pull/72
[#74]: https://github.com/AtmoScale/rustytree/pull/74
[#75]: https://github.com/AtmoScale/rustytree/pull/75
[#76]: https://github.com/AtmoScale/rustytree/pull/76
[#77]: https://github.com/AtmoScale/rustytree/pull/77
[#82]: https://github.com/AtmoScale/rustytree/pull/82
[#88]: https://github.com/AtmoScale/rustytree/pull/88
[#90]: https://github.com/AtmoScale/rustytree/pull/90
[#92]: https://github.com/AtmoScale/rustytree/pull/92
[#93]: https://github.com/AtmoScale/rustytree/pull/93
[#94]: https://github.com/AtmoScale/rustytree/pull/94
[#96]: https://github.com/AtmoScale/rustytree/pull/96
[#100]: https://github.com/AtmoScale/rustytree/pull/100
[#105]: https://github.com/AtmoScale/rustytree/pull/105
[#106]: https://github.com/AtmoScale/rustytree/pull/106
[#107]: https://github.com/AtmoScale/rustytree/pull/107
[#108]: https://github.com/AtmoScale/rustytree/pull/108
[#111]: https://github.com/AtmoScale/rustytree/pull/111
[#112]: https://github.com/AtmoScale/rustytree/pull/112
[#114]: https://github.com/AtmoScale/rustytree/pull/114
[#115]: https://github.com/AtmoScale/rustytree/pull/115
[#116]: https://github.com/AtmoScale/rustytree/pull/116
[#117]: https://github.com/AtmoScale/rustytree/pull/117
[#120]: https://github.com/AtmoScale/rustytree/pull/120
[#121]: https://github.com/AtmoScale/rustytree/pull/121
[#122]: https://github.com/AtmoScale/rustytree/pull/122
[#124]: https://github.com/AtmoScale/rustytree/pull/124
[#125]: https://github.com/AtmoScale/rustytree/pull/125
[#126]: https://github.com/AtmoScale/rustytree/pull/126
[#127]: https://github.com/AtmoScale/rustytree/pull/127
[#129]: https://github.com/AtmoScale/rustytree/pull/129
[#130]: https://github.com/AtmoScale/rustytree/pull/130
[#132]: https://github.com/AtmoScale/rustytree/pull/132
[#134]: https://github.com/AtmoScale/rustytree/pull/134
[#139]: https://github.com/AtmoScale/rustytree/pull/139
[#140]: https://github.com/AtmoScale/rustytree/pull/140
[#141]: https://github.com/AtmoScale/rustytree/pull/141
[#144]: https://github.com/AtmoScale/rustytree/pull/144
[#145]: https://github.com/AtmoScale/rustytree/pull/145
[#147]: https://github.com/AtmoScale/rustytree/pull/147
[#149]: https://github.com/AtmoScale/rustytree/pull/149
[#150]: https://github.com/AtmoScale/rustytree/pull/150
[#151]: https://github.com/AtmoScale/rustytree/pull/151
[#154]: https://github.com/AtmoScale/rustytree/pull/154
[#155]: https://github.com/AtmoScale/rustytree/pull/155
[#156]: https://github.com/AtmoScale/rustytree/pull/156
[#158]: https://github.com/AtmoScale/rustytree/pull/158
[#159]: https://github.com/AtmoScale/rustytree/pull/159
[#161]: https://github.com/AtmoScale/rustytree/pull/161
[#165]: https://github.com/AtmoScale/rustytree/pull/165
[#168]: https://github.com/AtmoScale/rustytree/pull/168
[#169]: https://github.com/AtmoScale/rustytree/pull/169
[#170]: https://github.com/AtmoScale/rustytree/pull/170
[#171]: https://github.com/AtmoScale/rustytree/pull/171
[#172]: https://github.com/AtmoScale/rustytree/pull/172
[#173]: https://github.com/AtmoScale/rustytree/pull/173
[#174]: https://github.com/AtmoScale/rustytree/pull/174
[#175]: https://github.com/AtmoScale/rustytree/pull/175
[#184]: https://github.com/AtmoScale/rustytree/pull/184
[#185]: https://github.com/AtmoScale/rustytree/pull/185
[#189]: https://github.com/AtmoScale/rustytree/pull/189
[#190]: https://github.com/AtmoScale/rustytree/pull/190
[#192]: https://github.com/AtmoScale/rustytree/pull/192
[#195]: https://github.com/AtmoScale/rustytree/pull/195
[#198]: https://github.com/AtmoScale/rustytree/pull/198
[#201]: https://github.com/AtmoScale/rustytree/pull/201
[#202]: https://github.com/AtmoScale/rustytree/pull/202
[#205]: https://github.com/AtmoScale/rustytree/pull/205
[#207]: https://github.com/AtmoScale/rustytree/pull/207
[#208]: https://github.com/AtmoScale/rustytree/pull/208
[#213]: https://github.com/AtmoScale/rustytree/pull/213
[#214]: https://github.com/AtmoScale/rustytree/pull/214
[#215]: https://github.com/AtmoScale/rustytree/pull/215
[#221]: https://github.com/AtmoScale/rustytree/pull/221
[#222]: https://github.com/AtmoScale/rustytree/pull/222
[#223]: https://github.com/AtmoScale/rustytree/pull/223
[#224]: https://github.com/AtmoScale/rustytree/pull/224
[#225]: https://github.com/AtmoScale/rustytree/pull/225
[#227]: https://github.com/AtmoScale/rustytree/pull/227
[#228]: https://github.com/AtmoScale/rustytree/pull/228
[#230]: https://github.com/AtmoScale/rustytree/pull/230
[#231]: https://github.com/AtmoScale/rustytree/pull/231
[#232]: https://github.com/AtmoScale/rustytree/pull/232
[#233]: https://github.com/AtmoScale/rustytree/pull/233
[#234]: https://github.com/AtmoScale/rustytree/pull/234
[#235]: https://github.com/AtmoScale/rustytree/pull/235
[#236]: https://github.com/AtmoScale/rustytree/pull/236
[#237]: https://github.com/AtmoScale/rustytree/pull/237
[#238]: https://github.com/AtmoScale/rustytree/pull/238
[#239]: https://github.com/AtmoScale/rustytree/pull/239
[#240]: https://github.com/AtmoScale/rustytree/pull/240
[#241]: https://github.com/AtmoScale/rustytree/pull/241
[#242]: https://github.com/AtmoScale/rustytree/pull/242
[#252]: https://github.com/AtmoScale/rustytree/pull/252
[#253]: https://github.com/AtmoScale/rustytree/pull/253
[#254]: https://github.com/AtmoScale/rustytree/pull/254
[#255]: https://github.com/AtmoScale/rustytree/pull/255
[#256]: https://github.com/AtmoScale/rustytree/pull/256
[#257]: https://github.com/AtmoScale/rustytree/pull/257
[#260]: https://github.com/AtmoScale/rustytree/pull/260
[#261]: https://github.com/AtmoScale/rustytree/pull/261
[#262]: https://github.com/AtmoScale/rustytree/pull/262
[#275]: https://github.com/AtmoScale/rustytree/pull/275
[#276]: https://github.com/AtmoScale/rustytree/pull/276
[#278]: https://github.com/AtmoScale/rustytree/pull/278
[#279]: https://github.com/AtmoScale/rustytree/pull/279
[#280]: https://github.com/AtmoScale/rustytree/pull/280
[#281]: https://github.com/AtmoScale/rustytree/pull/281
[#282]: https://github.com/AtmoScale/rustytree/pull/282
[#283]: https://github.com/AtmoScale/rustytree/pull/283
[#287]: https://github.com/AtmoScale/rustytree/pull/287
[#291]: https://github.com/AtmoScale/rustytree/pull/291
[#293]: https://github.com/AtmoScale/rustytree/pull/293
[#292]: https://github.com/AtmoScale/rustytree/pull/292
[#296]: https://github.com/AtmoScale/rustytree/pull/296
[#298]: https://github.com/AtmoScale/rustytree/pull/298
[#299]: https://github.com/AtmoScale/rustytree/pull/299
[#300]: https://github.com/AtmoScale/rustytree/pull/300
[#304]: https://github.com/AtmoScale/rustytree/pull/304
