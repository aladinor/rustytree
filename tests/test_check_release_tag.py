"""`tools/check_release_tag.py`, the first job of a tag run of release.yml (#197)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "tools" / "check_release_tag.py"


def _run(
    ref_name: str | None, *args: str, script: Path = _SCRIPT
) -> subprocess.CompletedProcess[str]:
    """Run the script as the workflow does: the tag in `GITHUB_REF_NAME`."""
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_REF_NAME"}
    if ref_name is not None:
        env["GITHUB_REF_NAME"] = ref_name
    return subprocess.run(
        [sys.executable, str(script), *args], env=env, capture_output=True, text=True
    )


@pytest.fixture
def check_tag(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(_SCRIPT.parent))
    from check_release_tag import check_tag

    return check_tag


@pytest.mark.parametrize(
    ("tag", "cargo_version", "built"),
    [
        ("v0.8.0", "0.8.0", "0.8.0"),
        ("v0.8.0-rc.1", "0.8.0-rc.1", "0.8.0rc1"),
        ("v0.8.0rc1", "0.8.0-rc.1", "0.8.0rc1"),
        ("v0.8.0-alpha.2", "0.8.0-alpha.2", "0.8.0a2"),
        ("v0.8.0b3", "0.8.0-beta.3", "0.8.0b3"),
    ],
)
def test_matching_tag(check_tag, tag: str, cargo_version: str, built: str) -> None:
    assert check_tag(tag, cargo_version) == built


@pytest.mark.parametrize(
    ("tag", "cargo_version"),
    [
        ("v0.8.0", "0.7.0"),
        ("v0.8.0", "0.8.0-rc.1"),
        ("v0.8.0-rc.1", "0.8.0"),
        ("v0.8.0-rc.2", "0.8.0-rc.1"),
        ("v0.8.0-beta.1", "0.8.0-rc.1"),
        ("v0.8.0.post1", "0.8.0"),
        # Equal as `Version` objects, but not the version that is built.
        ("v0.8", "0.8.0"),
    ],
)
def test_mismatched_tag(check_tag, tag: str, cargo_version: str) -> None:
    with pytest.raises(ValueError, match="but Cargo.toml says"):
        check_tag(tag, cargo_version)


@pytest.mark.parametrize(
    "tag",
    ["", "v", "0.8.0", "vv0.8.0", "V0.8.0", "version-0.8.0", "v0.8.0-oops", "v0.8.0;id", "v$(id)"],
)
def test_tag_that_is_not_a_version(check_tag, tag: str) -> None:
    with pytest.raises(ValueError, match="is not `v` followed by a version"):
        check_tag(tag, "0.8.0")


def test_cargo_version_without_a_pep440_form(check_tag) -> None:
    with pytest.raises(ValueError, match="has no PEP 440 form"):
        check_tag("v0.8.0-nightly", "0.8.0-nightly")


def test_script_accepts_the_tag_of_this_cargo_toml() -> None:
    version = tomllib.loads((_ROOT / "Cargo.toml").read_text())["package"]["version"]
    from_env = _run(f"v{version}")
    assert from_env.returncode == 0, from_env.stderr
    by_hand = _run(None, f"v{version}")
    assert by_hand.returncode == 0, by_hand.stderr


@pytest.mark.parametrize("ref_name", ["v999.0.0", "vnot-a-version", None])
def test_script_fails_without_a_traceback(ref_name: str | None) -> None:
    result = _run(ref_name)
    assert result.returncode == 1
    assert result.stderr.startswith("error: ")
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("pyproject", "error"),
    [
        ('[project]\nname = "x"\ndynamic = ["version"]\n', None),
        # maturin takes the version from Cargo.toml in these two as well.
        ('[build-system]\nrequires = ["maturin"]\n', None),
        (None, None),
        # A hotfix branch from v0.7.0: the wheels would carry 0.7.0.
        ('[project]\nname = "x"\nversion = "0.7.0"\n', "has a static version '0.7.0'"),
        # Refused even when equal: the next bump would miss it.
        ('[project]\nname = "x"\nversion = "0.7.1"\n', "has a static version '0.7.1'"),
        ('[project]\nname = "x"\n', 'needs `dynamic = ["version"]`'),
    ],
)
def test_script_checks_where_the_version_comes_from(
    tmp_path: Path, pyproject: str | None, error: str | None
) -> None:
    script = tmp_path / "tools" / _SCRIPT.name
    script.parent.mkdir()
    shutil.copy(_SCRIPT, script)
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "x"\nversion = "0.7.1"\n')
    if pyproject is not None:
        (tmp_path / "pyproject.toml").write_text(pyproject)

    result = _run("v0.7.1", script=script)

    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1
        assert result.stderr.startswith("error: pyproject.toml ")
        assert error in result.stderr
