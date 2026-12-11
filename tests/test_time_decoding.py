"""Default time decoding infers CF time dtypes from metadata.

For default time decoding (``decode_times`` true but not a coder) rustytree
decodes with xarray's ``CFDatetimeCoder(infer_dtype="metadata")``, which
infers a CF time variable's decoded dtype from its ``units``, ``calendar``,
``use_cftime`` and ``time_unit`` instead of reading its first and last
values (`rustytree.backend._time_decoding`). Earlier releases got the same
effect by replacing xarray's private ``_decode_cf_datetime_dtype`` for the
duration of each decode, which was not thread-safe.

These tests pin, for each form ``decode_times`` can take, what rustytree
passes to xarray, that the open then equals ``engine="zarr"`` given those
arguments, which reads the open makes, the ``use_cftime`` keyword's
``FutureWarning`` count, xarray's read of the values where metadata cannot
decide, its ``ValueError`` when values decode to another dtype than
inferred, and that overlapping opens from several threads change nothing
in xarray.
"""

from __future__ import annotations

import sys
import threading
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr
from xarray.coders import CFDatetimeCoder, CFTimedeltaCoder

from rustytree import backend

HOURS = "hours since 2020-01-01"

#: Shapes of the two time variables of `_store`, so reads tell them apart.
T_READ = ((4,), np.dtype("int64"))
TV_READ = ((5,), np.dtype("int64"))


def _store(
    path: Path,
    units: str = HOURS,
    t_values: list[int] | None = None,
    tv_values: list[int] | None = None,
    groups: tuple[str, ...] = ("a",),
) -> Path:
    """Per group: a CF time dimension coordinate `t` (4 values), a CF time
    variable `tv` along another dimension (5 values), a timedelta `lag`
    stored with a ``dtype`` attribute of ``timedelta64[s]`` and a float `v`."""
    root = zarr.create_group(store=str(path), zarr_format=3)
    t_values = list(range(4)) if t_values is None else t_values
    tv_values = list(range(5)) if tv_values is None else tv_values
    for name in groups:
        group = root.create_group(name)
        t = group.create_array("t", shape=(4,), dtype="int64", dimension_names=("t",))
        t[:] = np.array(t_values)
        t.attrs.update({"units": units, "calendar": "standard"})
        tv = group.create_array("tv", shape=(5,), dtype="int64", dimension_names=("m",))
        tv[:] = np.array(tv_values)
        tv.attrs.update({"units": units})
        lag = group.create_array("lag", shape=(4,), dtype="int64", dimension_names=("t",))
        lag[:] = np.arange(4)
        lag.attrs.update({"units": "seconds", "dtype": "timedelta64[s]"})
        v = group.create_array("v", shape=(4,), dtype="float32", dimension_names=("t",))
        v[:] = 1.0
    return path


def _open_rustytree(store: Path, lazy: bool, **kwargs: Any) -> xr.DataTree:
    return xr.open_datatree(str(store), engine="rustytree", lazy_indexes=lazy, **kwargs)


def _open_zarr(store: Path, **kwargs: Any) -> xr.DataTree:
    return xr.open_datatree(str(store), engine="zarr", consolidated=False, **kwargs)


def _contents(dt: xr.DataTree) -> dict[str, dict[str, tuple[str, list[Any]]]]:
    """Every variable's dtype and values, by group (reads everything)."""
    return {
        node.path: {
            name: (str(var.dtype), var.values.tolist())
            for name, var in node.to_dataset(inherit=False).variables.items()
        }
        for node in dt.subtree
    }


def _future_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]


# ---- what rustytree passes to xarray, per form of `decode_times` ------------------


def _kwargs(**overrides: Any) -> dict[str, Any]:
    base = {
        "mask_and_scale": True,
        "decode_times": True,
        "concat_characters": True,
        "decode_coords": True,
        "drop_variables": None,
        "use_cftime": None,
        "decode_timedelta": None,
    }
    return {**base, **overrides}


def _is_metadata_coder(coder: Any, use_cftime: bool | None, warns: bool) -> bool:
    expected_type = backend._UseCftimeKeywordCoder if warns else CFDatetimeCoder
    return (
        type(coder) is expected_type
        and coder.infer_dtype == "metadata"
        and coder.use_cftime is use_cftime
        and coder.time_unit == "ns"
    )


def _is_default_timedelta_coder(coder: Any) -> bool:
    """`CFTimedeltaCoder()`, the coder xarray makes for `decode_times=True`."""
    return (
        type(coder) is CFTimedeltaCoder
        and coder.time_unit is None
        and coder.decode_via_units is False
        and coder.decode_via_dtype is True
    )


@pytest.mark.parametrize("use_cftime", [None, True, False])
def test_default_decoding_gets_the_metadata_coder(use_cftime: bool | None) -> None:
    out = backend._time_decoding(_kwargs(use_cftime=use_cftime), ["t"])
    assert _is_metadata_coder(out["decode_times"], use_cftime, warns=use_cftime is not None)
    assert out["use_cftime"] is None
    assert _is_default_timedelta_coder(out["decode_timedelta"])
    unchanged = ("mask_and_scale", "concat_characters", "decode_coords", "drop_variables")
    assert {k: out[k] for k in unchanged} == {k: _kwargs()[k] for k in unchanged}


@pytest.mark.parametrize("decode_timedelta", [True, False, CFTimedeltaCoder(time_unit="s")])
def test_a_given_decode_timedelta_is_kept(decode_timedelta: Any) -> None:
    out = backend._time_decoding(_kwargs(decode_timedelta=decode_timedelta), ["t"])
    assert _is_metadata_coder(out["decode_times"], None, warns=False)
    assert out["decode_timedelta"] is decode_timedelta


@pytest.mark.parametrize("decode_times", [False, None, 0])
def test_no_time_decoding_is_left_as_it_is(decode_times: Any) -> None:
    kwargs = _kwargs(decode_times=decode_times, use_cftime=True)
    assert backend._time_decoding(kwargs, ["t"]) == kwargs


@pytest.mark.parametrize(
    "coder",
    [
        CFDatetimeCoder(),
        CFDatetimeCoder(infer_dtype="data"),
        CFDatetimeCoder(infer_dtype="metadata", time_unit="s"),
        CFDatetimeCoder(use_cftime=True),
    ],
)
def test_a_callers_coder_is_kept_as_it_is(coder: CFDatetimeCoder) -> None:
    settings = vars(coder).copy()
    out = backend._time_decoding(_kwargs(decode_times=coder), ["t"])
    assert out["decode_times"] is coder
    assert vars(coder) == settings
    assert out["decode_timedelta"] is None
    # `use_cftime` next to a coder is passed on, for xarray to refuse.
    out = backend._time_decoding(_kwargs(decode_times=coder, use_cftime=True), ["t"])
    assert out["use_cftime"] is True


def test_mappings_are_resolved_per_variable() -> None:
    data_coder = CFDatetimeCoder(infer_dtype="data")
    timedelta_coder = CFTimedeltaCoder(time_unit="s")
    out = backend._time_decoding(
        _kwargs(
            decode_times={"t": True, "tv": data_coder, "off": False},
            use_cftime={"t": False},
            decode_timedelta={"lag": timedelta_coder},
        ),
        ["t", "tv", "off", "lag", "v"],
    )
    dt, uc, td = out["decode_times"], out["use_cftime"], out["decode_timedelta"]
    assert set(dt) == set(uc) == set(td) == {"t", "tv", "off", "lag", "v"}
    assert _is_metadata_coder(dt["t"], False, warns=True) and uc["t"] is None
    assert dt["tv"] is data_coder and td["tv"] is None
    assert dt["off"] is False and td["off"] is None
    assert td["lag"] is timedelta_coder and _is_metadata_coder(dt["lag"], None, warns=False)
    assert _is_metadata_coder(dt["v"], None, warns=False)
    assert _is_default_timedelta_coder(td["v"]) and _is_default_timedelta_coder(td["t"])


def test_an_empty_decode_times_mapping_is_left_as_it_is() -> None:
    kwargs = _kwargs(decode_times={})
    assert backend._time_decoding(kwargs, ["t"]) is kwargs


def test_a_scalar_option_next_to_a_mapping_applies_to_every_variable() -> None:
    out = backend._time_decoding(_kwargs(use_cftime={"t": False}), ["t", "tv"])
    assert _is_metadata_coder(out["decode_times"]["t"], False, warns=True)
    assert _is_metadata_coder(out["decode_times"]["tv"], None, warns=False)


# ---- the opens: reads, and parity with engine="zarr" --------------------------------


@pytest.mark.parametrize("lazy", [False, True], ids=["default", "lazy"])
def test_an_ordinary_open_reads_no_time_variable(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], lazy: bool
) -> None:
    """Neither the time dimension coordinate (pre-fetched on a default open,
    not read on a lazy one) nor the other time variable is read at open."""
    store = _store(tmp_path / "t.zarr", groups=("a", "b"))
    dt = _open_rustytree(store, lazy)
    assert track_raw_indexing_calls == []
    for group in "ab":
        assert dt[group]["t"].dtype == dt[group]["tv"].dtype == np.dtype("datetime64[ns]")
    assert _contents(dt) == _contents(_open_zarr(store))


@pytest.mark.parametrize("lazy", [False, True], ids=["default", "lazy"])
def test_a_callers_data_coder_reads_the_first_and_last_values(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], lazy: bool
) -> None:
    """`CFDatetimeCoder(infer_dtype="data")` gets xarray's default inference
    back: the first and last values of each time variable are read (a
    default open has the dimension coordinate in memory already)."""
    store = _store(tmp_path / "t.zarr")
    coder = CFDatetimeCoder(infer_dtype="data")
    dt = _open_rustytree(store, lazy, decode_times=coder)
    expected = [TV_READ] * 2 + ([T_READ] * 2 if lazy else [])
    assert sorted(track_raw_indexing_calls) == sorted(expected)
    assert _contents(dt) == _contents(_open_zarr(store, decode_times=coder))


#: name: (rustytree's open kwargs, the engine="zarr" kwargs they amount to)
_PARITY: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "default": (
        {},
        {
            "decode_times": CFDatetimeCoder(infer_dtype="metadata"),
            "decode_timedelta": CFTimedeltaCoder(),
        },
    ),
    "decode_times=True": (
        {"decode_times": True},
        {
            "decode_times": CFDatetimeCoder(infer_dtype="metadata"),
            "decode_timedelta": CFTimedeltaCoder(),
        },
    ),
    # `xr.open_*` drops a None decoder option, so the backend's default applies.
    "decode_times=None": (
        {"decode_times": None},
        {
            "decode_times": CFDatetimeCoder(infer_dtype="metadata"),
            "decode_timedelta": CFTimedeltaCoder(),
        },
    ),
    "use_cftime=False": (
        {"use_cftime": False},
        {
            "decode_times": CFDatetimeCoder(use_cftime=False, infer_dtype="metadata"),
            "decode_timedelta": CFTimedeltaCoder(),
        },
    ),
    "decode_timedelta=False": (
        {"decode_timedelta": False},
        {"decode_times": CFDatetimeCoder(infer_dtype="metadata"), "decode_timedelta": False},
    ),
    "decode_times=False": ({"decode_times": False}, {"decode_times": False}),
    "decode_cf=False": ({"decode_cf": False}, {"decode_cf": False}),
    "coder-time_unit-s": (
        {"decode_times": CFDatetimeCoder(time_unit="s")},
        {"decode_times": CFDatetimeCoder(time_unit="s")},
    ),
    "coder-metadata": (
        {"decode_times": CFDatetimeCoder(infer_dtype="metadata", time_unit="s")},
        {"decode_times": CFDatetimeCoder(infer_dtype="metadata", time_unit="s")},
    ),
    "mapping-decode_times": (
        {"decode_times": {"tv": False}},
        {
            "decode_times": {
                "t": CFDatetimeCoder(infer_dtype="metadata"),
                "tv": False,
                "lag": CFDatetimeCoder(infer_dtype="metadata"),
                "v": CFDatetimeCoder(infer_dtype="metadata"),
            },
            "decode_timedelta": {name: CFTimedeltaCoder() for name in ("t", "lag", "v")},
        },
    ),
    "mapping-decode_timedelta": (
        {"decode_timedelta": {"lag": False}},
        {
            "decode_times": CFDatetimeCoder(infer_dtype="metadata"),
            "decode_timedelta": {
                "t": CFTimedeltaCoder(),
                "tv": CFTimedeltaCoder(),
                "lag": False,
                "v": CFTimedeltaCoder(),
            },
        },
    ),
}


@pytest.mark.filterwarnings("ignore:Usage of 'use_cftime' as a kwarg is deprecated")
@pytest.mark.parametrize("lazy", [False, True], ids=["default", "lazy"])
@pytest.mark.parametrize("case", list(_PARITY))
def test_open_equals_engine_zarr_with_the_metadata_coder(
    tmp_path: Path, case: str, lazy: bool
) -> None:
    """Each form of the time options opens as `engine="zarr"` does with the
    arguments rustytree passes to xarray for it, and, where the time dtypes
    do not depend on how they are inferred, as `engine="zarr"` does with the
    caller's own arguments."""
    rustytree_kwargs, zarr_kwargs = _PARITY[case]
    store = _store(tmp_path / "t.zarr")
    actual = _contents(_open_rustytree(store, lazy, **rustytree_kwargs))
    assert actual == _contents(_open_zarr(store, **zarr_kwargs))
    # The timedelta stays `timedelta64[s]`, as with the caller's arguments:
    # next to a bare `CFDatetimeCoder` xarray would decode it to `[ns]`.
    assert actual == _contents(_open_zarr(store, **rustytree_kwargs))


@pytest.mark.parametrize("lazy", [False, True], ids=["default", "lazy"])
@pytest.mark.parametrize(
    "kwargs",
    [{"use_cftime": False}, {"use_cftime": True}, {"use_cftime": {"t": False}}],
    ids=["False", "True", "mapping"],
)
def test_use_cftime_keyword_warns_as_often_as_engine_zarr(
    tmp_path: Path, kwargs: dict[str, Any], lazy: bool
) -> None:
    """xarray warns once per variable it decodes with the deprecated
    ``use_cftime`` keyword (time or not, here 4 per group); rustytree's
    substituted coder issues the same warning the same number of times."""
    if kwargs["use_cftime"] is True:
        pytest.importorskip("cftime")
    store = _store(tmp_path / "t.zarr", groups=("a", "b"))
    with warnings.catch_warnings(record=True) as ours:
        warnings.simplefilter("always")
        actual = _contents(_open_rustytree(store, lazy, **kwargs))
    with warnings.catch_warnings(record=True) as theirs:
        warnings.simplefilter("always")
        expected = _contents(_open_zarr(store, **kwargs))
    assert _future_warnings(ours) == _future_warnings(theirs)
    per_group = 1 if isinstance(kwargs["use_cftime"], dict) else 4
    assert _future_warnings(ours) == [backend._USE_CFTIME_KEYWORD_WARNING] * (2 * per_group)
    assert actual == expected


def test_use_cftime_keyword_warning_points_outside_xarray(tmp_path: Path) -> None:
    store = _store(tmp_path / "t.zarr")
    with pytest.warns(FutureWarning) as record:
        _open_rustytree(store, False, use_cftime=False)
    assert all("/xarray/" not in w.filename for w in record)


def test_use_cftime_next_to_a_coder_is_refused_as_by_xarray(tmp_path: Path) -> None:
    store = _store(tmp_path / "t.zarr")
    kwargs = {"decode_times": CFDatetimeCoder(), "use_cftime": False}
    with pytest.raises(TypeError, match="use_cftime") as ours:
        _open_rustytree(store, True, **kwargs)
    with pytest.raises(TypeError, match="use_cftime") as theirs:
        _open_zarr(store, **kwargs)
    assert str(ours.value) == str(theirs.value)


# ---- where metadata cannot decide, xarray reads ---------------------------------------


@pytest.mark.parametrize(
    ("units", "t_values"),
    [
        # A reference date `datetime64[ns]` cannot hold: dates near it need
        # cftime, but the stored dates (in 2000) do not.
        ("days since 0001-01-01", [730120, 730121, 730122, 730123]),
        # The synthetic dates (the reference date and one unit later)
        # overflow `datetime64[ns]`; the stored ones (all 0) do not.
        ("days since 2262-04-11", [0, 0, 0, 0]),
    ],
    ids=["year-1", "synthetic-overflow"],
)
@pytest.mark.parametrize("lazy", [False, True], ids=["default", "lazy"])
def test_undecided_metadata_falls_back_to_reading_values(
    tmp_path: Path,
    track_raw_indexing_calls: list[tuple],
    units: str,
    t_values: list[int],
    lazy: bool,
) -> None:
    if units.startswith("days since 0001"):
        # xarray decodes any date after a year-1 reference through cftime.
        pytest.importorskip("cftime")
    store = _store(tmp_path / "t.zarr", units=units, t_values=t_values, tv_values=[0] + t_values)
    dt = _open_rustytree(store, lazy)
    expected = [TV_READ] * 2 + ([T_READ] * 2 if lazy else [])
    assert sorted(track_raw_indexing_calls) == sorted(expected)
    assert dt["a"]["t"].dtype == np.dtype("datetime64[ns]")
    metadata = {
        "decode_times": CFDatetimeCoder(infer_dtype="metadata"),
        "decode_timedelta": CFTimedeltaCoder(),
    }
    assert _contents(dt) == _contents(_open_zarr(store, **metadata))
    assert _contents(dt) == _contents(_open_zarr(store))


# ---- values that decode to another dtype than inferred ------------------------------


def _out_of_range_store(tmp_path: Path) -> Path:
    """`days since 2000-01-01` with a date in 3095 in each time variable:
    metadata infers `datetime64[ns]`, the values need cftime dates."""
    return _store(
        tmp_path / "t.zarr",
        units="days since 2000-01-01",
        t_values=[5, 6, 7, 400000],
        tv_values=[5, 6, 7, 8, 400000],
    )


def test_out_of_range_values_raise_on_read_of_a_lazy_open(tmp_path: Path) -> None:
    pytest.importorskip("cftime")
    store = _out_of_range_store(tmp_path)
    dt = _open_rustytree(store, True)
    assert dt["a"]["t"].dtype == dt["a"]["tv"].dtype == np.dtype("datetime64[ns]")
    for name in ("t", "tv"):
        with pytest.raises(ValueError, match="as inferred from metadata"):
            dt["a"][name].values


def test_out_of_range_index_raises_at_a_default_open_as_engine_zarr(tmp_path: Path) -> None:
    """A default open builds the index, which decodes the coordinate."""
    pytest.importorskip("cftime")
    store = _out_of_range_store(tmp_path)
    with pytest.raises(ValueError, match="as inferred from metadata") as ours:
        _open_rustytree(store, False)
    metadata = CFDatetimeCoder(infer_dtype="metadata")
    with pytest.raises(ValueError, match="as inferred from metadata") as theirs:
        _open_zarr(store, decode_times=metadata)
    assert str(ours.value).splitlines()[0] == str(theirs.value).splitlines()[0]


@pytest.mark.parametrize("lazy", [False, True], ids=["default", "lazy"])
def test_out_of_range_values_open_with_the_data_coder(tmp_path: Path, lazy: bool) -> None:
    """The remedy the error names gives the time variables `engine="zarr"`
    gives by default: cftime dates. (Next to a coder xarray decodes the
    timedelta to `[ns]`, here as on `engine="zarr"`.)"""
    pytest.importorskip("cftime")
    store = _out_of_range_store(tmp_path)
    coder = CFDatetimeCoder(infer_dtype="data")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unable to decode time axis")
        actual = _contents(_open_rustytree(store, lazy, decode_times=coder))
        assert actual == _contents(_open_zarr(store, decode_times=coder))
        default = _contents(_open_zarr(store))
    for name in ("t", "tv"):
        assert actual["/a"][name] == default["/a"][name]
        assert actual["/a"][name][0] == "object"


def test_fractional_values_raise_with_a_coarse_metadata_coder(tmp_path: Path) -> None:
    """Without cftime: fractional seconds with `time_unit="s"` decode to
    `datetime64[ms]`, not to the `datetime64[s]` inferred from metadata."""
    path = tmp_path / "f.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    tv = root.create_array("tv", shape=(4,), dtype="float64", dimension_names=("m",))
    tv[:] = np.array([0.0, 0.5, 1.0, 1.5])
    tv.attrs["units"] = "seconds since 2000-01-01"
    coder = CFDatetimeCoder(time_unit="s", infer_dtype="metadata")
    for engine, extra in (("rustytree", {}), ("zarr", {"consolidated": False})):
        ds = xr.open_dataset(str(path), engine=engine, decode_times=coder, **extra)
        assert ds["tv"].dtype == np.dtype("datetime64[s]")
        with pytest.raises(ValueError, match="as inferred from metadata"):
            ds["tv"].values


# ---- threads ------------------------------------------------------------------------


@pytest.fixture
def frequent_thread_switches() -> Iterator[None]:
    """Make the interpreter switch threads every 10 us instead of every 5 ms,
    so that overlapping opens interleave within each group's decode."""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        yield
    finally:
        sys.setswitchinterval(interval)


def test_overlapping_opens_from_threads_change_nothing_in_xarray(
    tmp_path: Path, frequent_thread_switches: None
) -> None:
    """Many opens at once from several threads leave xarray's time decoding
    as it was and each gives the tree a lone open gives.

    Earlier releases swapped xarray's private
    `xarray.coding.times._decode_cf_datetime_dtype` in and out around each
    group's decode, and overlapping opens restored it out of order, leaving
    the swapped one in place for good (seen on every run of this test
    against that code, with the frequent thread switches)."""
    from xarray.coding import times

    before = {name: getattr(times, name) for name in dir(times)}
    store = _store(tmp_path / "t.zarr", groups=tuple("abcdefgh"))
    expected = {lazy: _contents(_open_rustytree(store, lazy)) for lazy in (False, True)}
    n_threads, n_opens = 8, 12
    start = threading.Barrier(n_threads)

    def opens(i: int) -> list[tuple[bool, dict[str, Any]]]:
        start.wait()
        out = []
        for j in range(n_opens):
            lazy = (i + j) % 2 == 0
            out.append((lazy, _contents(_open_rustytree(store, lazy))))
        return out

    with ThreadPoolExecutor(n_threads) as pool:
        results = [r for f in [pool.submit(opens, i) for i in range(n_threads)] for r in f.result()]

    assert times._decode_cf_datetime_dtype is before["_decode_cf_datetime_dtype"]
    after = {name: getattr(times, name) for name in dir(times)}
    assert after.keys() == before.keys()
    assert all(after[name] is before[name] for name in before)
    assert len(results) == n_threads * n_opens
    for lazy, contents in results:
        assert contents == expected[lazy]
