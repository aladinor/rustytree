"""Build a local store shaped like a two-level radar DataTree, for open-path profiling.

Mirrors the layout of the public ``s3://nexrad-arco/KLOT`` Icechunk repository
(issue #119): an empty root, ``T`` top-level groups that each hold a shared,
CF-time-encoded 1-D ``vcp_time`` coordinate, scalar coordinates (numeric and
vlen ``string``) and a 1-D data variable, and under each of them sweep groups
with 3-D ``(vcp_time, azimuth, range)`` moments, 1-D ``azimuth`` and ``range``
dimension coordinates, a 1-D non-dimension coordinate, 2-D CF-time and float
coordinates and two 1-D variables. Attributes copy KLOT's, including the base64
``_FillValue`` wire form.

Tiny data, real metadata: the coordinates are written, the moments are left
unwritten (they read as their fill value). Writes a plain Zarr v3 directory
store, a local Icechunk repository, or both.

Never run by CI or ``pytest``.

Example::

    python benchmarks/synthetic_tree.py --groups 185 --out /tmp/synth
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

#: Moments of a "surveillance" sweep and of a "doppler" sweep, as in KLOT.
MOMENTS_SURV = ("DBZH", "PHIDP", "RHOHV", "ZDR")
MOMENTS_DOPPLER = ("DBZH", "VRADH", "WRADH")
MOMENTS_FULL = ("WRADH", "PHIDP", "VRADH", "DBZH", "ZDR", "CCORH", "RHOHV")

NAN64 = "AAAAAAAA+H8="  # float64 NaN, base64, as KLOT stores it
# KLOT's moment `_FillValue` wire form: float64 -999.0, base64, which KLOT
# stores this way on its float32 moments.
FILL_M999_F64 = "AAAAAAA4j8A="
FILL_M9999_F64 = "AAAAAICHw8A="  # float64 -9999.0, base64, as KLOT stores it

MOMENT_ATTRS = {
    "DBZH": ("radar_equivalent_reflectivity_factor_h", "Equivalent reflectivity factor H", "dBZ"),
    "VRADH": (
        "radial_velocity_of_scatterers_away_from_instrument",
        "Radial velocity H",
        "m/s",
    ),
    "WRADH": ("radar_spectrum_width", "Doppler spectrum width H", "m/s"),
    "PHIDP": ("radar_differential_phase_hv", "Differential phase HV", "degrees"),
    "ZDR": ("radar_differential_reflectivity_hv", "Log differential reflectivity H/V", "dB"),
    "CCORH": ("clutter_correction_h", "Clutter Correction H", "unitless"),
    "RHOHV": ("radar_correlation_coefficient_hv", "Correlation coefficient HV", "unitless"),
}

TOP_ATTRS = {
    "instrument_name": "SYNT",
    "Conventions": "Cf/Radial instrument_parameters radar_parameters",
    "version": "2.1",
    "title": "Synthetic radar tree",
    "institution": "none",
    "references": "None",
    "source": "synthetic",
    "history": "None",
    "comment": "built by benchmarks/synthetic_tree.py",
    "dynamic_scan_type": "standard",
    "mpda_vcp": False,
    "base_tilt_vcp": False,
    "num_base_tilts": 0,
    "vcp_truncated": False,
    "vcp_sequence_active": False,
    "doppler_velocity_resolution": 0.5,
    "vcp_pulse_width": "short",
    "avset_enabled": True,
    "ebc_enabled": True,
    "super_res_status": 2,
    "rda_build_number": 2420,
    "operational_mode": 4,
    "dataset_id": "synthetic",
    "time_domain": "2026-07-21 to Present",
    "attribution": "synthetic",
}

SWEEP_ATTRS = {
    "waveform_type": "staggered_pulse_pair",
    "channel_config": "constant_phase",
    "super_resolution": 14,
    "sails_cut": False,
    "sails_sequence_number": 0,
    "mrle_cut": False,
    "mrle_sequence_number": 0,
    "mpda_cut": False,
    "base_tilt_cut": False,
}


def layout(groups: int) -> list[int]:
    """Sweep counts per top-level group for a tree of ``groups`` groups in all.

    KLOT has 185 groups: the root, 12 top-level groups and 172 sweeps, about
    14.3 sweeps per top-level group; other sizes keep that ratio.
    """
    if groups < 3:
        raise ValueError("need at least 3 groups (root, one top, one sweep)")
    tops = max(1, round((groups - 1) / 15.4))
    sweeps = groups - 1 - tops
    base, extra = divmod(sweeps, tops)
    return [base + (1 if i < extra else 0) for i in range(tops)]


def _arr(group, name, data, *, dims, chunks, dtype=None, fill=None, attrs=None, write=True):
    data = np.asarray(data) if data is not None else None
    shape = data.shape if data is not None else None
    a = group.create_array(
        name,
        shape=shape,
        dtype=dtype if dtype is not None else data.dtype,
        chunks=chunks,
        dimension_names=dims,
        fill_value=fill,
        attributes=attrs or {},
        compressors=ZstdCodec(),
    )
    if write and data is not None:
        a[...] = data
    return a


def _empty(group, name, shape, *, dims, chunks, dtype, fill, attrs):
    return group.create_array(
        name,
        shape=shape,
        dtype=dtype,
        chunks=chunks,
        dimension_names=dims,
        fill_value=fill,
        attributes=attrs,
        compressors=ZstdCodec(),
    )


def build(store, groups: int, ntime: int, nazimuth: int, nrange: int) -> int:
    """Write the tree into ``store``; return the number of groups written."""
    root = zarr.open_group(store, mode="w", zarr_format=3)
    written = 1
    rng = np.random.default_rng(0)
    base_ns = np.int64(2_400_000_000_000_000_000)  # ~2026 in ns since 1950
    for t, nsweeps in enumerate(layout(groups)):
        top = root.create_group(
            f"VCP-{100 + t}",
            attributes={
                **TOP_ATTRS,
                "scan_name": f"VCP-{100 + t}",
                "number_elevation_cuts": nsweeps,
                "actual_elevation_cuts": nsweeps,
            },
        )
        written += 1
        vcp_time = base_ns + np.arange(ntime, dtype=np.int64) * 300_000_000_000
        _arr(
            top,
            "altitude",
            np.int64(200),
            dims=None,
            chunks=(),
            attrs={"long_name": "altitude", "units": "meters", "standard_name": "altitude"},
            fill=0,
        )
        _arr(
            top,
            "latitude",
            np.float64(41.6),
            dims=None,
            chunks=(),
            fill=np.nan,
            attrs={
                "_FillValue": NAN64,
                "long_name": "latitude",
                "units": "degrees_north",
                "positive": "up",
                "standard_name": "latitude",
            },
        )
        _arr(
            top,
            "longitude",
            np.float64(-88.1),
            dims=None,
            chunks=(),
            fill=np.nan,
            attrs={
                "_FillValue": NAN64,
                "long_name": "longitude",
                "units": "degrees_east",
                "standard_name": "longitude",
            },
        )
        for sname, val in (
            ("follow_mode", "none"),
            ("prt_mode", "fixed"),
            ("sweep_mode", "azimuth_surveillance"),
        ):
            _arr(
                top,
                sname,
                np.array(val, dtype=object),
                dims=None,
                chunks=(),
                dtype=str,
                fill="",
                attrs={},
            )
        if t % 2 == 0:
            for sname, val in (("platform_type", "fixed"), ("instrument_type", "radar")):
                _arr(
                    top,
                    sname,
                    np.array(val, dtype=object),
                    dims=None,
                    chunks=(),
                    dtype=str,
                    fill="",
                    attrs={"coordinates": "altitude latitude longitude"},
                )
            coords = (
                "altitude follow_mode instrument_type latitude longitude platform_type "
                "prt_mode sweep_mode"
            )
        else:
            coords = "altitude follow_mode latitude longitude prt_mode sweep_mode"
        _arr(
            top,
            "volume_number",
            np.arange(ntime, dtype=np.int64),
            dims=("vcp_time",),
            chunks=(1,),
            fill=0,
            attrs={"coordinates": coords, "_FillValue": -9999},
        )
        _arr(
            top,
            "vcp_time",
            vcp_time,
            dims=("vcp_time",),
            chunks=(1_000_000,),
            fill=0,
            attrs={
                "standard_name": "time",
                "long_name": "time of volume coverage pattern scan",
                "axis": "T",
                "description": "Volume Coverage Pattern time since start of volume scan",
                "units": "nanoseconds since 1950-01-01",
                "calendar": "proleptic_gregorian",
                "_FillValue": -9999,
            },
        )
        for s in range(nsweeps):
            sw = top.create_group(f"sweep_{s}", attributes=dict(SWEEP_ATTRS))
            written += 1
            moments = (MOMENTS_SURV, MOMENTS_DOPPLER, MOMENTS_FULL)[s % 3]
            nr = nrange if s % 2 == 0 else nrange // 2
            for m in moments:
                std, lng, units = MOMENT_ATTRS[m]
                _empty(
                    sw,
                    m,
                    (ntime, nazimuth, nr),
                    dims=("vcp_time", "azimuth", "range"),
                    chunks=(1, nazimuth, nr),
                    dtype="float32",
                    fill=np.nan,
                    attrs={
                        "standard_name": std,
                        "long_name": lng,
                        "units": units,
                        "coordinates": "elevation time",
                        "_FillValue": FILL_M999_F64,
                    },
                )
            _arr(
                sw,
                "azimuth",
                np.arange(nazimuth, dtype=np.float64) + 0.5,
                dims=("azimuth",),
                chunks=(nazimuth,),
                fill=np.nan,
                attrs={
                    "_FillValue": NAN64,
                    "standard_name": "ray_azimuth_angle",
                    "long_name": "azimuth_angle_from_true_north",
                    "units": "degrees",
                    "axis": "radial_azimuth_coordinate",
                },
            )
            _arr(
                sw,
                "range",
                (2125.0 + 250.0 * np.arange(nr)).astype(np.float32),
                dims=("range",),
                chunks=(nr,),
                fill=np.nan,
                attrs={
                    "standard_name": "projection_range_coordinate",
                    "long_name": "range_to_measurement_volume",
                    "units": "meters",
                    "axis": "radial_range_coordinate",
                    "meters_between_gates": 250.0,
                    "spacing_is_constant": "true",
                    "meters_to_center_of_first_gate": 2125.0,
                    "_FillValue": NAN64,
                },
            )
            elev = np.full(nazimuth, 0.5 + s, dtype=np.float64)
            _arr(
                sw,
                "elevation",
                elev,
                dims=("azimuth",),
                chunks=(nazimuth,),
                fill=np.nan,
                attrs={
                    "standard_name": "ray_elevation_angle",
                    "long_name": "elevation_angle_from_horizontal_plane",
                    "units": "degrees",
                    "axis": "radial_elevation_coordinate",
                    "_FillValue": NAN64,
                },
            )
            _arr(
                sw,
                "ray_elevation_angle",
                np.broadcast_to(elev, (ntime, nazimuth)) + rng.normal(0, 0.01, (ntime, nazimuth)),
                dims=("vcp_time", "azimuth"),
                chunks=(1, nazimuth),
                fill=np.nan,
                attrs={
                    "standard_name": "ray_elevation_angle",
                    "long_name": "elevation_angle_from_horizontal_plane",
                    "units": "degrees",
                    "axis": "radial_elevation_coordinate",
                    "coordinates": "elevation time",
                    "_FillValue": FILL_M9999_F64,
                },
            )
            _arr(
                sw,
                "sweep_number",
                np.full(ntime, s, dtype=np.float32),
                dims=("vcp_time",),
                chunks=(1,),
                fill=np.nan,
                attrs={"_FillValue": FILL_M9999_F64},
            )
            _arr(
                sw,
                "sweep_fixed_angle",
                np.full(ntime, 0.5 + s, dtype=np.float32),
                dims=("vcp_time",),
                chunks=(1,),
                fill=np.nan,
                attrs={"_FillValue": FILL_M9999_F64},
            )
            t2 = vcp_time[:, None] + (np.arange(nazimuth, dtype=np.int64) * 50_000_000)[None, :]
            _arr(
                sw,
                "time",
                t2,
                dims=("vcp_time", "azimuth"),
                chunks=(1, nazimuth),
                fill=0,
                attrs={
                    "standard_name": "time",
                    "units": "nanoseconds since 1950-01-01T00:00:00.00",
                    "calendar": "proleptic_gregorian",
                    "_FillValue": -9999,
                },
            )
    return written


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--groups", type=int, default=185, help="groups in all (default: %(default)s)")
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output directory; an existing tree<N>.zarr or tree<N>.icechunk in it is replaced",
    )
    p.add_argument("--ntime", type=int, default=4)
    p.add_argument("--nazimuth", type=int, default=360)
    p.add_argument("--nrange", type=int, default=64)
    p.add_argument("--kind", choices=("zarr", "icechunk", "both"), default="both")
    a = p.parse_args(argv)
    # Checked before anything is deleted: `layout` raises for too few groups.
    if a.groups < 3:
        p.error("--groups must be at least 3 (root, one top, one sweep)")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.kind in ("zarr", "both"):
        path = a.out / f"tree{a.groups}.zarr"
        shutil.rmtree(path, ignore_errors=True)
        n = build(zarr.storage.LocalStore(path), a.groups, a.ntime, a.nazimuth, a.nrange)
        print(f"zarr: {path} ({n} groups)")
    if a.kind in ("icechunk", "both"):
        import icechunk

        path = a.out / f"tree{a.groups}.icechunk"
        shutil.rmtree(path, ignore_errors=True)
        repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
        session = repo.writable_session("main")
        n = build(session.store, a.groups, a.ntime, a.nazimuth, a.nrange)
        session.commit("synthetic tree")
        print(f"icechunk: {path} ({n} groups)")
    assert n == a.groups, (n, a.groups)


if __name__ == "__main__":
    main()
