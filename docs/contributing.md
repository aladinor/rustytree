# Contributing

This is a young project, so the workflow is still shaping up — open an issue
first if you're planning a non-trivial change.

## Local setup

You need Rust 1.95+ (`rust-version` in `Cargo.toml`), Python 3.12+ and
[uv](https://docs.astral.sh/uv/). `uv sync` makes the venv, installs the
Python dependencies and compiles the Rust extension (through
[maturin](https://www.maturin.rs/)'s PEP 517 hook):

```bash
git clone https://github.com/AtmoScale/rustytree.git
cd rustytree
uv sync --extra dev
.venv/bin/pytest tests/
```

After an edit to the Rust code, rebuild in place. maturin is not in the `dev`
extra, so install it first (and again after a later `uv sync`, which removes
it):

```bash
uv pip install --python .venv/bin/python maturin
.venv/bin/maturin develop --release
```

To run the demo notebook, install Jupyter and xradar (which the notebook
imports) first; they are not in the `dev` extra:

```bash
uv pip install jupyterlab xradar
.venv/bin/jupyter lab notebooks/klot_demo.ipynb
```

Neither needs AWS credentials: the notebook reads the public KLOT store
anonymously.

## Validation gates

Every PR must pass these before review (install maturin first, see
[Local setup](#local-setup)):

```bash
cargo fmt --check
cargo clippy --all-targets --all-features --locked -- -D warnings
cargo test
.venv/bin/maturin develop
.venv/bin/pytest tests/
```

CI runs the same chain on every push to `main` and every pull request
([`.github/workflows/ci.yml`](https://github.com/AtmoScale/rustytree/blob/main/.github/workflows/ci.yml)) against Python
3.12 and 3.14.

## Documentation site

The pages of `docs/` are also built as a website, with Sphinx. Build it from
the root of the repo, then open `docs/_build/html/index.html`:

```bash
uvx --python 3.13 --from sphinx --with-requirements docs/requirements.txt \
  sphinx-build -W --keep-going -b html docs docs/_build/html
```

The packages of the site are pinned in `docs/requirements.txt`. The cards and
tabs come from [`sphinx-design`](https://sphinx-design.readthedocs.io/) and its
`:::` blocks, which GitHub shows as plain text.

This needs no Rust build. `-W` makes every warning an error. Links to other
projects (`intersphinx_mapping` in `docs/conf.py`) need the network; a site that
cannot be reached leaves its names as plain text and does not fail the build.
In `docs/`, link to
another page by its file name (`getting-started.md#inputs`), and to a file outside
`docs/` by its full GitHub URL, so that links work on GitHub and on the site.

## Measurements

Timing and throughput figures added or changed in `docs/`, `README.md`,
`CHANGELOG.md` entries and PR bodies from #184 on come from release builds
(`maturin develop --release`, or an installed wheel), and say so. Earlier
figures that name no build are pre-existing: report them, do not block on
them (#188 went through the ones known when the rule was added). An
expectation for a network-bound open (a rough range that depends on the
reader's connection) is not a measurement of a build and needs no build or
machine. The `maturin develop` of the gates above is a dev build, whose
unoptimised Rust code can be several times slower: a read of one slot of a
16.8 MB local shard before #161 took 78 ms in a dev build and 11 to 12 ms in
a release build (#180). Time nothing right after the gates without
rebuilding with `--release` first. A figure that could only be taken on a
dev build says so next to it. Byte counts and request counts do not depend
on the build. State the machine, the store (local disk or object storage)
and how the figure was taken (median or minimum of how many runs, fresh
process or not).

## Branching and PR workflow

- One feature per branch. Names: `feat/<topic>`, `fix/<topic>`,
  `chore/<topic>`, `docs/<topic>`, `ci/<topic>`. No commits to `main` after
  the inaugural commit.
- [Conventional Commits](https://www.conventionalcommits.org/) for messages
  (`feat:`, `fix:`, `chore:`, `docs:`, `refactor:`, `test:`, `perf:`,
  `build:`, `ci:`). Subject ≤ 72 chars; body wraps at 80.
- Sign your commits where possible.
- One PR = one logical change. Toolchain bumps, refactors, and feature work
  each get their own PR.
- PR base is always `main` unless deliberately stacking on another open PR
  (and even then, retarget to `main` before merge).

## Bumping icechunk

The icechunk crate, `typetag` and the Python `icechunk` minor are bumped by
hand and together; the header of `.github/dependabot.yml` says why. The same
PR also extends `KNOWN_TAGS` in `src/error.rs` with the serde tags the new
release adds to the credentials and the storage of a session: they are the
only values the error for an unreadable session shows, and every other one is
`<redacted>`. The test
`known_tags_are_those_the_linked_icechunk_expects_and_the_newer_ones` fails
until the list equals the tags of the types it probes (a tag the release
drops leaves the list too); a new tagged type has to be probed there by hand.
Add exact names only, never a pattern.

## Per-PR audit

For any PR touching Rust source or build configuration:

1. Confirm the validation gates above all pass locally.
2. Re-read the diff for: unjustified `unsafe`, swallowed errors, redundant
   clones, premature abstractions, dead code.
3. If you used AI tooling to draft the PR, surface the review findings in a
   PR comment and apply or rebut each one.

A missing audit comment is a request-changes item on substantive Rust PRs.

## Review process

PRs are reviewed with the multi-agent process in [`REVIEW.md`](https://github.com/AtmoScale/rustytree/blob/main/REVIEW.md):
what a failure looks like in this repo, what is always flagged, which paths a
person must approve, and how rounds, merge gates and follow-ups work. It runs
in a Claude Code session with the Workflow tool, on the script
[`tools/review/pr-review.workflow.js`](https://github.com/AtmoScale/rustytree/blob/main/tools/review/pr-review.workflow.js).
The Workflow tool loads a script only from the session's working directory,
so start the session in a checkout that holds the script (any checkout of
`main`), and run `git fetch origin` there first: reviewers read the PR with
`git show origin/<branch>:<path>`, and `guide` must be readable from there.
Before and after each launch, run `tools/review/launch.py`, which checks the
commit and records the launch ("Launching a review" in
[`REVIEW.md`](https://github.com/AtmoScale/rustytree/blob/main/REVIEW.md)).
Pass `scriptPath` as the script's absolute path in that checkout, and args
like these (the args are documented at the top of the script):

```json
{
  "guide": "/home/me/rustytree/REVIEW.md",
  "models": {
    "finder": "opus",
    "finder_overrides": {"read": "fable", "security": "fable"},
    "verifier": "fable"
  },
  "prs": [{
    "number": 123,
    "branch": "fix/stepped-reads",
    "head": "<head commit of the PR, 40 characters>",
    "author": "<author of the PR>",
    "intent": "fix: read stepped slices of sharded arrays as engine=\"zarr\" does",
    "files": ["CHANGELOG.md", "src/shards.rs", "tests/test_stepped_reads.py"],
    "unsafeFiles": [],
    "gates": {"path": "/home/me/gates-123.txt", "sha": "<head commit of the PR>"},
    "issue": "<the body of the issue the PR closes>",
    "round": 1
  }]
}
```

- `models`: the object in
  [`tools/review/models.json`](https://github.com/AtmoScale/rustytree/blob/main/tools/review/models.json), as is, or its
  `profiles.light` object for a Markdown-only PR (see "Choosing models" in
  [`REVIEW.md`](https://github.com/AtmoScale/rustytree/blob/main/REVIEW.md)).
- `head`: `gh pr view N --json headRefOid --jq .headRefOid`. `author` is only
  for the record.
- `files`: `gh pr diff N --name-only`; with `unsafeFiles` it sets the tier.
- `unsafeFiles`: `git grep -l -w unsafe origin/<branch> -- '*.rs'` (the
  workflow keeps the files in `files`, and accepts git grep's
  `origin/<branch>:` prefix). Without it, a changed Rust file that holds
  `unsafe` cannot raise the tier, and the workflow logs that.
- `gates` (optional): `path`, a file with the output of the test gates above,
  run once at the PR head, and `sha`, that commit. Reviewers rely on it
  instead of running full suites again.
- `issue` (optional): `gh issue view N --json body --jq .body`.
- Round 2 and later review only the fix commits: `round: 2` (or more);
  `files` and `unsafeFiles` for those commits only
  (`git diff --name-only <last reviewed sha> origin/<branch>`); and
  `prFiles`, the PR's whole list (`gh pr diff N --name-only`), which the
  verifiers judge scope against. After a redesign, `scope: "full"` reviews the
  whole PR again: `files` and `unsafeFiles` are then the PR's whole lists, as
  in round 1.

The workflow returns a report per PR and posts nothing to GitHub.

## CHANGELOG

Every PR appends an entry under `[Unreleased]` in
[`CHANGELOG.md`](https://github.com/AtmoScale/rustytree/blob/main/CHANGELOG.md) using
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) subsections
(`Added` / `Changed` / `Deprecated` / `Removed` / `Fixed` / `Security`).
A missing entry is a request-changes item.

## Releases

See [`release-process.md`](release-process.md).

## Issue triage

- Bug reports: include the `xr.open_datatree(...)` call shape, store layout
  (icechunk vs vanilla, v2 vs v3, local vs remote), Python/Rust versions,
  and the full traceback.
- Feature requests: link to the bottleneck issue/PR in upstream `pydata/xarray`
  if relevant; benchmarks help the case.
