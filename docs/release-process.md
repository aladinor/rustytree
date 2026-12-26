# Release process

Releases are tag-driven: pushing a `vX.Y.Z` tag triggers
[`.github/workflows/release.yml`](https://github.com/AtmoScale/rustytree/blob/main/.github/workflows/release.yml),
which builds wheels (manylinux x86_64 + manylinux aarch64 + macOS
arm64, CPython 3.12 + 3.13 + 3.14), builds an sdist, and attaches
everything to a GitHub Release with auto-generated notes. The tag must
be `v` plus the version in `Cargo.toml`; otherwise the run fails before
it builds anything (see [If the tag does not match](#if-the-tag-does-not-match)).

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
   [`CHANGELOG.md`](https://github.com/AtmoScale/rustytree/blob/main/CHANGELOG.md) to pick a version.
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
   pre-release shows its PEP 440 form, `X.Y.Zrc1`).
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
5. Tag and push from `main`. The tag is `v` plus `Cargo.toml`'s version
   (`v0.8.0-rc.1` and `v0.8.0rc1` both match `0.8.0-rc.1`); the second
   line checks it before the push (it needs `packaging`, which the dev
   environment has):
   ```bash
   git checkout main && git pull --ff-only
   python tools/check_release_tag.py vX.Y.Z
   git tag -s vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```
6. Watch the Release workflow run. Once green, edit the auto-
   generated GitHub Release notes if useful (the auto notes mostly
   list the merged PRs since the last tag).

### If the tag does not match

The first job of a tag run, `tag matches Cargo.toml`, runs
[`tools/check_release_tag.py`](https://github.com/AtmoScale/rustytree/blob/main/tools/check_release_tag.py) on the
tagged commit. When the tag names another version, or no version at all,
the job fails and every other job is skipped: nothing is built, and no
GitHub Release or PyPI version is created. No version number is used up.
To fix it:

1. Delete the wrong tag, on the remote and locally. Nothing was released
   from it, so this is safe, unlike for the tag of a published release. It
   is required when the tag's name was right and its commit wrong: the
   right tag then has the same name.
   ```bash
   git push origin :refs/tags/<wrong-tag>
   git tag -d <wrong-tag>
   ```
2. Tag the commit whose `Cargo.toml` says `X.Y.Z` as `vX.Y.Z` and push
   it, as in step 5 above.

The job also fails when `pyproject.toml` has a static `version`, because
maturin would build that one instead of `Cargo.toml`'s.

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

The `release` and `pypi-publish` jobs are gated on
`startsWith(github.ref, 'refs/tags/v')`, and the tag check runs only on a
tag, so you can `workflow_dispatch` the build matrix from a release-prep
branch without cutting an actual release — useful for dry-running the
matrix before the real tag push. Dispatch it from a branch: a dispatch
from a `v*` tag is a tag run, and publishes.

Jobs get a read-only token (`contents: read`) unless they declare more:
`release` has `contents: write`, to create the GitHub Release, and
`pypi-publish` has `id-token: write`, for trusted publishing. A dry run
does not exercise those two.

Every action in the workflows is pinned to a full commit SHA, with its tag in
a comment. Dependabot opens a weekly PR that updates both; it is merged by
hand.

## Enable PyPI publishing

Done: the `pypi-publish` job in `release.yml` is live, and every
`vX.Y.Z` tag push publishes to PyPI in addition to the GitHub Release
(0.6.0 was published that way). How it is set up, for reference:

1. The project on PyPI is `rustytree-xarray`.
2. Trusted publishing is configured on PyPI for the GitHub repo
   `AtmoScale/rustytree`, the workflow file `release.yml`, and the
   environment name `pypi`. See
   [PyPI's docs](https://docs.pypi.org/trusted-publishers/).
3. The `pypi` environment exists in repo Settings → Environments
   (no secrets: trusted publishing uses OIDC).

## Publish the docs

[Read the Docs](https://about.readthedocs.com/) builds and hosts the site from
[`.readthedocs.yaml`](https://github.com/AtmoScale/rustytree/blob/main/.readthedocs.yaml).
Set it up once, after that file is on `main`:

1. Sign in at [app.readthedocs.org](https://app.readthedocs.org/) with
   GitHub, and install the Read the Docs GitHub App for this repo when asked.
2. *Add project*, choose `AtmoScale/rustytree`, and keep the name `rustytree`
   (it sets the address, `rustytree.readthedocs.io`) and the default branch
   `main`.
3. In *Settings*, keep the default version `latest`. `v0.8.0` and older tags
   have no `.readthedocs.yaml`, so a build of them, or of `stable` before the
   next release, fails. `stable` can become the default after that release.
4. In *Settings* → *Pull request builds*, check that *Build pull requests for
   this project* is on.
5. To keep a copy of the docs per release, add an automation rule that
   activates new tags.

From then on:

- A push to `main` rebuilds `latest`.
- A pull request gets a build with a preview link, reported as a check.
- A release tag (`vX.Y.Z`) moves `stable` to it. With the rule of step 5 it
  also gets its own version.

## Hotfix releases

For a `0.x.y → 0.x.(y+1)` hotfix:

1. Create `hotfix/vX.Y.(Y+1)` from the previous release tag (not
   `main`), apply the fix, follow the cut-a-release flow above.
   A tag run uses the `release.yml` of the tagged commit, and 0.7.0 and
   older have no tag check: bring `main`'s `release.yml` and
   `tools/check_release_tag.py` onto the branch first. On such a branch
   `pyproject.toml` also has a static `version`, which maturin builds
   instead of `Cargo.toml`'s: replace it with `dynamic = ["version"]`, as
   on `main`, and set the two copies written by hand there to the new
   version: `__version__` in `python/rustytree/__init__.py` and the
   assert in `tests/test_phase1_scaffold.py`.
2. Cherry-pick the fix back onto `main` if it's not already there.

## After a release

- Yanking: if a release is broken, `gh release edit vX.Y.Z --draft`
  hides the GitHub Release, and on PyPI an owner yanks the version on
  the project page (`https://pypi.org/manage/project/rustytree-xarray/releases/`,
  *Options* → *Yank*), which makes `pip` skip it unless pinned exactly.
  Don't `git tag -d` the pushed tag of a release — it makes downstream installs
  inscrutable.
- Bug reports against a released version: tag them with
  `regression-X.Y.Z` for triage.
