"""Fail when a release tag does not name the version in Cargo.toml.

`.github/workflows/release.yml` runs this before it builds anything on a tag
run. The version written in Cargo.toml is the one maturin puts in the wheels
and the sdist, unless pyproject.toml has a static `version`, which this
refuses. PyPI never accepts the same version twice, so a wrong tag has to
stop the run before anything is uploaded.

The tag is `$GITHUB_REF_NAME`, or the first argument for a check by hand:

    python tools/check_release_tag.py v0.8.0

Needs Python 3.11+ and `packaging`.
"""

from __future__ import annotations

import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]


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

    try:
        # `Version` accepts a leading `v`, but does not require it.
        if not re.match(r"v\d", tag):
            raise InvalidVersion(tag)
        tagged = str(Version(tag))
    except InvalidVersion as err:
        raise ValueError(f"tag {tag!r} is not `v` followed by a version") from err

    if tagged != expected:
        raise ValueError(
            f"tag {tag!r} names version {tagged}, but Cargo.toml says {cargo_version!r} "
            f"(built as {expected})"
        )
    return expected


def check_version_source(pyproject: dict[str, Any]) -> None:
    """Raise `ValueError` unless maturin takes the version from Cargo.toml.

    A static `[project].version` wins over Cargo.toml's, as in 0.7.0 and older.
    Without a `[project]` table maturin uses Cargo.toml's metadata.
    """
    project = pyproject.get("project")
    if project is None:
        return
    if "version" in project:
        raise ValueError(
            f"pyproject.toml has a static version {project['version']!r}, which maturin builds "
            'instead of Cargo.toml\'s: replace it with `dynamic = ["version"]`'
        )
    if "version" not in project.get("dynamic", []):
        raise ValueError('pyproject.toml `[project]` needs `dynamic = ["version"]`')


def main(argv: list[str]) -> int:
    tag = argv[0] if argv else os.environ.get("GITHUB_REF_NAME", "")
    cargo_toml = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    cargo_version = cargo_toml["package"]["version"]
    pyproject_toml = ROOT / "pyproject.toml"
    # maturin builds without a pyproject.toml too, from Cargo.toml alone.
    pyproject = (
        tomllib.loads(pyproject_toml.read_text(encoding="utf-8")) if pyproject_toml.exists() else {}
    )
    try:
        check_version_source(pyproject)
        version = check_tag(tag, cargo_version)
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"tag {tag!r} matches Cargo.toml: {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
