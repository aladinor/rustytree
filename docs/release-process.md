# Release process

Releases are tag-driven: pushing a `vX.Y.Z` tag triggers
[`.github/workflows/release.yml`](../.github/workflows/release.yml),
which builds wheels (manylinux x86_64 + manylinux aarch64 + macOS
arm64, CPython 3.12 + 3.13 + 3.14), builds an sdist, and attaches
everything to a GitHub Release with auto-generated notes.

PyPI publishing is enabled via trusted-publishing OIDC; every
`vX.Y.Z` tag publishes to PyPI alongside the GitHub Release. See
**Enable PyPI publishing** below for the one-time setup that's
already been done.

## Versioning

Follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Pre-1.0 (`0.x.y`): `MINOR` may include breaking changes; `PATCH`
should not.

## Cutting a release

1. Confirm `main` is green and look at `[Unreleased]` in
   [`CHANGELOG.md`](../CHANGELOG.md) to pick a version.
2. Open a `chore/release-vX.Y.Z` branch and bump `[package].version`
   in `Cargo.toml`, the only place the version is written. maturin
   copies it into the wheel and sdist metadata (`pyproject.toml`
   declares `dynamic = ["version"]`), and `rustytree.__version__`
   reads it from the installed package's metadata. A pre-release is
   written in semver (`X.Y.Z-rc.1`); the wheel carries its PEP 440
   form (`X.Y.Zrc1`).

   Then move the `rustytree` package entry in `Cargo.lock` to it,
   and check that no dependency moved and that Cargo accepts the
   lock as it is:
   ```bash
   cargo update --workspace --offline                     # the workspace's own entry only
   git diff Cargo.lock                                    # one line
   cargo metadata --locked --format-version 1 >/dev/null  # fails if the lock needs changes
   ```
   In CI, `tests/test_phase1_scaffold.py` checks that the metadata
   maturin writes for each pytest job's `maturin develop` install
   carries `Cargo.toml`'s version, and the cargo job's `--locked`
   fails on a `Cargo.lock` left behind. The release wheels and sdist
   are built by `release.yml`, which uploads them without installing
   or testing them: step 4's dry run is what checks their version.
3. Roll the CHANGELOG: rename `## [Unreleased]` to
   `## [X.Y.Z] - YYYY-MM-DD`, add a fresh empty `## [Unreleased]`
   block above it, and update the link refs at the bottom of the
   file.
4. Run the validation chain locally
   (see [`contributing.md`](contributing.md)). Dry-run the release
   matrix on the release-prep branch (the `workflow_dispatch` run
   described under [What the workflow builds](#what-the-workflow-builds))
   and check that every artefact carries the new version: each
   filename, each wheel's `METADATA` and the sdist's `PKG-INFO` (a
   pre-release shows its PEP 440 form, `X.Y.Zrc1`). Nothing checks
   the tag against this version automatically yet
   ([#197](https://github.com/aladinor/rustytree/issues/197)).
   ```bash
   gh workflow run release.yml --ref chore/release-vX.Y.Z
   sleep 10                                   # let the run register
   RUN=$(gh run list --workflow release.yml --branch chore/release-vX.Y.Z \
     --event workflow_dispatch --limit 1 --json databaseId --jq '.[0].databaseId')
   gh run watch "$RUN" --exit-status
   gh run download "$RUN" --dir dist-check    # one directory per artefact
   ls dist-check/*/                           # 9 wheels + 1 sdist, all X.Y.Z
   for w in dist-check/*/*.whl; do unzip -p "$w" '*.dist-info/METADATA' | grep ^Version; done
   for s in dist-check/sdist/*.tar.gz; do tar -xzOf "$s" "$(basename "$s" .tar.gz)/PKG-INFO" | grep ^Version; done
   ```
   Then merge the release-prep PR.
5. Tag and push from `main`:
   ```bash
   git checkout main && git pull --ff-only
   git tag -s vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```
6. Watch the Release workflow run. Once green, edit the auto-
   generated GitHub Release notes if useful (the auto notes mostly
   list the merged PRs since the last tag).

## What the workflow builds

- **Wheels**: 9 cells (linux x86_64 + linux aarch64 + macOS arm64) ×
  (CPython 3.12 + 3.13 + 3.14). manylinux tag is `auto` — `maturin-action`
  selects the most compatible tag the build supports
  (`manylinux_2_17` / `manylinux2014` as of 0.5.2). The aarch64 cells
  build natively on the `ubuntu-24.04-arm` runner, with no QEMU or
  cross-compile.
- **Sdist**: one universal `.tar.gz`. Lets people on platforms we
  don't ship wheels for (Windows, macOS Intel, linux musl) build
  from source via `pip install rustytree-xarray --no-binary rustytree-xarray`.

The `release` job is gated on `startsWith(github.ref, 'refs/tags/v')`,
so you can `workflow_dispatch` the build matrix from a release-prep
branch without cutting an actual release — useful for dry-running the
matrix before the real tag push.

## Enable PyPI publishing

Done: the `pypi-publish` job in `release.yml` is live, and every
`vX.Y.Z` tag push publishes to PyPI in addition to the GitHub Release
(0.6.0 was published that way). How it is set up, for reference:

1. The project on PyPI is `rustytree-xarray`.
2. Trusted publishing is configured on PyPI for the GitHub repo
   `aladinor/rustytree`, the workflow file `release.yml`, and the
   environment name `pypi`. See
   [PyPI's docs](https://docs.pypi.org/trusted-publishers/).
3. The `pypi` environment exists in repo Settings → Environments
   (no secrets: trusted publishing uses OIDC).

## Hotfix releases

For a `0.x.y → 0.x.(y+1)` hotfix:

1. Create `hotfix/vX.Y.(Y+1)` from the previous release tag (not
   `main`), apply the fix, follow the cut-a-release flow above.
2. Cherry-pick the fix back onto `main` if it's not already there.

## After a release

- Yanking: if a release is broken, `gh release edit vX.Y.Z --draft`
  hides the GitHub Release, and on PyPI an owner yanks the version on
  the project page (`https://pypi.org/manage/project/rustytree-xarray/releases/`,
  *Options* → *Yank*), which makes `pip` skip it unless pinned exactly.
  Don't `git tag -d` a pushed tag — it makes downstream installs
  inscrutable.
- Bug reports against a released version: tag them with
  `regression-X.Y.Z` for triage.
