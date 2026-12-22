"""Fail when a release tag does not name the version in Cargo.toml.

`.github/workflows/release.yml` runs this before it builds anything on a tag
run. The version written in Cargo.toml is the one maturin puts in the wheels
and the sdist, and PyPI never accepts the same version twice, so a wrong tag
has to stop the run before anything is uploaded.

The tag is `$GITHUB_REF_NAME`, or the first argument for a check by hand:

    python tools/check_release_tag.py v0.8.0

Needs Python 3.11+ and `packaging`.
"""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

from packaging.version import InvalidVersion, Version

CARGO_TOML = Path(__file__).resolve().parents[1] / "Cargo.toml"


def check_tag(tag: str, cargo_version: str) -> str:
    """Return the PEP 440 version both sides name; raise `ValueError` if they differ.

    A semver pre-release (`0.8.0-rc.1`) is built as its PEP 440 form
    (`0.8.0rc1`); the tag may be written either way. The normalised strings
    are compared, not the `Version` objects, for which `0.8` equals `0.8.0`.
    """
    try:
        expected = str(Version(cargo_version))
    except InvalidVersion as err:
        raise ValueError(f"Cargo.toml version {cargo_version!r} has no PEP 440 form") from err

    # `Version` itself accepts a leading `v`, so `vv0.8.0` would pass without
    # the digit check.
    number = tag.removeprefix("v")
    if number == tag or not number[:1].isdigit():
        raise ValueError(f"tag {tag!r} is not `v` followed by a version")
    try:
        tagged = str(Version(number))
    except InvalidVersion as err:
        raise ValueError(f"tag {tag!r} is not `v` followed by a version") from err

    if tagged != expected:
        raise ValueError(
            f"tag {tag!r} names version {tagged}, but Cargo.toml says {cargo_version!r} "
            f"(built as {expected})"
        )
    return expected


def main(argv: list[str]) -> int:
    tag = argv[0] if argv else os.environ.get("GITHUB_REF_NAME", "")
    cargo_version = tomllib.loads(CARGO_TOML.read_text(encoding="utf-8"))["package"]["version"]
    try:
        version = check_tag(tag, cargo_version)
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"tag {tag!r} matches Cargo.toml: {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
