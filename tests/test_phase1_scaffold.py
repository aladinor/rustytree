"""Plugin-discovery contract.

Phase 1 originally locked the scaffold's stub behaviour
(NotImplementedError). Phase 5 wired `open_datatree` and `open_dataset`
end-to-end, so the stub assertion was retired; what remains is the
plugin-discovery surface (entrypoint resolves, supports_groups True,
guess_can_open False), and the version contract: Cargo.toml is the only
place the version is written (#187).
"""

from __future__ import annotations

import importlib.metadata
import tomllib
from pathlib import Path

import pytest
import xarray as xr
from packaging.version import Version

import rustytree
from rustytree.backend import RustytreeBackendEntrypoint

_CARGO_TOML = Path(__file__).resolve().parents[1] / "Cargo.toml"


def test_version_is_the_installed_distribution_version() -> None:
    assert rustytree.__version__ == importlib.metadata.version("rustytree-xarray")


def test_installed_version_matches_cargo_toml() -> None:
    # Not tautological: the installed metadata was written by a maturin build,
    # so this fails when pyproject.toml gets a static `version` that differs
    # from Cargo.toml, or when the installed build is older than Cargo.toml.
    # `Version` because maturin writes a semver pre-release (`0.8.0-rc.1`) in
    # its PEP 440 form (`0.8.0rc1`).
    cargo_version = tomllib.loads(_CARGO_TOML.read_text())["package"]["version"]
    installed = importlib.metadata.version("rustytree-xarray")
    assert Version(installed) == Version(cargo_version), (
        f"installed {installed}, Cargo.toml {cargo_version}: rebuild (`maturin develop`)"
    )


def test_version_falls_back_when_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    # A source tree imported without an install has no distribution metadata.
    def not_installed(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", not_installed)
    assert rustytree._installed_version() == "0+unknown"


def test_rust_extension_importable() -> None:
    from rustytree._rustytree import open_datatree

    assert callable(open_datatree)


def test_xarray_engine_registered() -> None:
    engines = xr.backends.list_engines()
    assert "rustytree" in engines
    assert isinstance(engines["rustytree"], RustytreeBackendEntrypoint)


def test_supports_groups_advertised() -> None:
    assert RustytreeBackendEntrypoint.supports_groups is True


def test_guess_can_open_returns_false() -> None:
    ep = RustytreeBackendEntrypoint()
    assert ep.guess_can_open("anything.zarr") is False
