"""xarray ``BackendArray`` adapter over a Rust ``ZarrsArrayHandle``.

The walk hands back one ``ZarrsArrayHandle`` per array in each group's
``vars`` list. Wrapping it as ``RustyBackendArray`` lets xarray treat the
array like any other lazy ``BackendArray`` — chunk reads happen on
``__getitem__`` rather than at open time, and xarray's
``LazilyIndexedArray`` wrapper handles the index-translation gymnastics
for us.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from xarray.backends.common import BackendArray
from xarray.core import indexing


def cast_to_read_dtype(arr: np.ndarray, read_dtype: np.dtype) -> np.ndarray:
    """Cast `arr` to the dtype its read materialises, if it doesn't already
    match. A no-op (`astype(..., copy=False)` skips the copy when the dtype
    already matches) for every numeric dtype; string-like reads come back
    from Rust as an `object` array of `str` and are cast here to
    `StringDType` (vlen `string`) or `<U…` (`fixed_length_utf32`). Shared by
    the lazy read path below and the eager path in `backend.py`.
    """
    return arr.astype(read_dtype, copy=False)


def _sorted_positions(
    key: np.ndarray, axis: int, dim_size: int
) -> tuple[np.ndarray, np.ndarray | None, int | None]:
    """The distinct positions an integer-array `key` selects along `axis`
    (of length `dim_size`), ascending, as `int64`; the indices into them
    that give the key's own order and repeats, or None when the key is
    already ascending with no repeats; and their spacing when it is even
    (1 for one position), else None.

    Negative positions count from the end, and a position outside the axis
    raises `IndexError`, as NumPy indexing does. A dense key (the positions
    of a boolean mask) can hold millions of positions, so this makes a few
    passes over it and no Python object per position.
    """
    if key.ndim != 1 or key.dtype.kind not in "iu":
        raise IndexError(
            f"positions along axis {axis} must be a 1-D integer array, got {key.ndim}-D {key.dtype}"
        )
    if key.size == 0:
        return np.empty(0, dtype=np.int64), None, 1
    # One comparison pass for the usual key, ascending already (xarray
    # sorts its keys); then the bounds from its ends, not two more passes.
    ascending = _strictly_increasing(key)
    low, high = (int(key[0]), int(key[-1])) if ascending else (int(key.min()), int(key.max()))
    if low < -dim_size or high >= dim_size:
        outside = (key < -dim_size) | (key >= dim_size)
        raise IndexError(
            f"index {key[outside][0]} is out of bounds for axis {axis} with size {dim_size}"
        )
    # Every position is now in `-dim_size..dim_size`, so `int64` holds it,
    # also from `uint64`, and differences cannot wrap around.
    key = key.astype(np.int64, copy=False)
    if low < 0:
        key = np.where(key < 0, key + dim_size, key)
        ascending = _strictly_increasing(key)
    order = None
    if not ascending:
        key, order = np.unique(key, return_inverse=True)
    if len(key) < 2:
        return key, order, 1
    # Evenly spaced positions span `step * (n - 1)`: checked first, in O(1),
    # so a dense uneven key (a boolean mask) costs no further pass.
    step = int(key[1] - key[0])
    even = int(key[-1] - key[0]) == step * (len(key) - 1) and bool((np.diff(key) == step).all())
    return key, order, step if even else None


def _strictly_increasing(key: np.ndarray) -> bool:
    """Whether every element of the 1-D `key` is greater than the one before."""
    return bool((key[1:] > key[:-1]).all())


def _span(low: int, high: int, step: int) -> tuple[tuple[int, int], int]:
    """The range and step `read_subset` reads for the positions `low, low +
    step, ..., high` (ascending, `high - low` a multiple of `step`): from
    `low` to `high` inclusive, one position a plain one-element range."""
    return (low, high + 1), step if high > low else 1


class RustyBackendArray(BackendArray):
    """Lazy view over a Rust-side `ZarrsArrayHandle`.

    The handle is opened once during the walk (so shape and dtype are
    cached cheaply); this wrapper only fetches chunk bytes when xarray
    indexes into it. We advertise ``IndexingSupport.OUTER``:
    `ZarrsArrayHandle.read_subset` reads, along each axis, a range (stepped
    or not) or a list of positions, and every combination of one selected
    position per axis, as zarr-python's orthogonal indexing does (#162).
    xarray hands over a boolean mask as its positions, and reads a
    vectorized (pointwise) key as the outer selection of the positions it
    names along each axis, then picks the points from it in memory
    (`explicit_indexing_adapter`).
    """

    __slots__ = ("_handle", "shape", "dtype", "_read_dtype")

    def __init__(
        self,
        handle: Any,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: np.dtype | None = None,
        read_dtype: np.dtype | None = None,
    ) -> None:
        """Wrap ``handle``.

        Parameters
        ----------
        handle : ZarrsArrayHandle
            The Rust array handle.
        shape, dtype, read_dtype : optional
            The handle's shape and its two dtypes as `numpy.dtype`, when the
            caller has them already (each one asked of the handle is a call
            into Rust); taken from the handle when None.
        """
        self._handle = handle
        self.shape = tuple(handle.shape) if shape is None else shape
        # `dtype` is what the Variable declares; `_read_dtype` is what the read
        # materialises, the same dtype for every array. Variable-length `string`
        # is declared and read as numpy-2 `StringDType`, as `engine="zarr"`
        # declares it; `backend.py` sets `encoding["dtype"]` to it so xarray's
        # CF decoding keeps it instead of converting it to `object`.
        self.dtype = np.dtype(handle.dtype) if dtype is None else dtype
        self._read_dtype = np.dtype(handle.read_dtype) if read_dtype is None else read_dtype

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.ndarray:
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.OUTER,
            self._raw_indexing_method,
        )

    def _raw_indexing_method(self, key: tuple[Any, ...]) -> np.ndarray:
        # `key` is a tuple, one entry per dimension, each one of:
        #   - int    (collapse this axis)
        #   - slice  (any step: `explicit_indexing_adapter` passes a
        #            `BasicIndexer`'s slices through with their step, so
        #            `isel(t=slice(None, None, 2))`, `thin` and dask's fused
        #            chunk reads arrive here stepped; a negative step is
        #            normally rewritten by xarray's `_decompose_slice` into
        #            a positive-step slice plus an in-memory reversal, but
        #            a direct caller may still pass one)
        #   - 1-D integer ndarray  (positions along this axis, from an
        #            `OuterIndexer`: `isel(t=[0, 63])`, or the positions of a
        #            boolean mask or of a vectorized key; xarray sorts them,
        #            but they may repeat, and a direct caller may pass any
        #            order)
        # Translate every entry into an exclusive (start, stop) range and a
        # positive step, and remember which axes the int entries collapse so
        # we can squeeze them back out after the read. A stepped slice becomes
        # the range from its lowest to its highest selected position with the
        # step's magnitude: `read_subset` reads only the selected positions,
        # fetching only the chunks that hold one, so the gaps between them
        # are neither fetched nor allocated. A negative step selects the same
        # positions in reverse, so its axis is reversed after the read. An
        # array of positions is read as its sorted distinct positions: evenly
        # spaced ones as a stepped range, any others as a list `read_subset`
        # reads the same way (#162); the key's own order and repeats are
        # restored from the read afterwards.
        ranges: list[tuple[int, int]] = []
        steps: list[int] = []
        positions: list[np.ndarray | None] = [None] * len(self.shape)
        reordered_axes: list[tuple[int, np.ndarray]] = []
        reversed_axes: list[int] = []
        squeeze_axes: list[int] = []
        for axis, (entry, dim_size) in enumerate(zip(key, self.shape, strict=True)):
            if isinstance(entry, np.ndarray):
                selected, order, step = _sorted_positions(entry, axis, dim_size)
                if order is not None:
                    reordered_axes.append((axis, order))
                if len(selected) == 0:
                    ranges.append((0, 0))
                    steps.append(1)
                elif step is not None:
                    # One position, or evenly spaced ones: a stepped range.
                    span, step = _span(int(selected[0]), int(selected[-1]), step)
                    ranges.append(span)
                    steps.append(step)
                else:
                    # Any other list is read as its positions, which stand
                    # in for the range and step of the axis; Rust takes the
                    # `uint64` view of the array as it is, with no copy and
                    # no Python object per position.
                    ranges.append((0, dim_size))
                    steps.append(1)
                    positions[axis] = np.ascontiguousarray(selected).view(np.uint64)
            elif isinstance(entry, slice):
                start, stop, step = entry.indices(dim_size)
                if step == 1:
                    # A reversed slice is empty, not an error (`a[5:3] == []`).
                    # Normalised here on purpose: `read_subset` keeps a
                    # stricter `start <= stop` contract so a malformed range
                    # from any other caller still raises.
                    ranges.append((start, max(start, stop)))
                    steps.append(1)
                    continue
                selected = range(start, stop, step)
                if not selected:
                    # Empty: `read_subset` answers a `start == stop` range
                    # without fetching a chunk.
                    ranges.append((0, 0))
                    steps.append(1)
                    continue
                # `selected[0]` and `selected[-1]` are the first and last
                # positions (descending for a negative step); the range spans
                # both, and since its length minus one is a multiple of the
                # step, `range(low, high + 1, abs(step))` is exactly the
                # selected positions in ascending order. One position is a
                # plain one-element range.
                span, abs_step = _span(*sorted((selected[0], selected[-1])), abs(step))
                ranges.append(span)
                steps.append(abs_step)
                if step < 0 and len(selected) > 1:
                    reversed_axes.append(axis)
            else:
                # Integer index — clamp into a single-element slab and
                # mark the axis for squeezing.
                idx = int(entry)
                if idx < 0:
                    idx += dim_size
                ranges.append((idx, idx + 1))
                steps.append(1)
                squeeze_axes.append(axis)

        if any(listed is not None for listed in positions):
            flat = self._handle.read_subset(ranges, steps, positions=positions)
        elif all(step == 1 for step in steps):
            flat = self._handle.read_subset(ranges)
        else:
            flat = self._handle.read_subset(ranges, steps)
        out_shape = tuple(
            len(range(start, stop, step)) if listed is None else len(listed)
            for (start, stop), step, listed in zip(ranges, steps, positions, strict=True)
        )
        out = flat.reshape(out_shape)
        if reversed_axes:
            # A view: the read holds only the selected positions, so it pins
            # no more memory than the result itself.
            out = np.flip(out, axis=tuple(reversed_axes))
        for axis, order in reordered_axes:
            # The key's order and repeats, from its distinct positions: a
            # copy the size of the result.
            out = np.take(out, order, axis=axis)
        if squeeze_axes:
            out = out.squeeze(axis=tuple(squeeze_axes))
        # String-like dtypes come back from Rust as an `object` array of Python
        # `str` (the `numpy` crate can only build `object` arrays); cast to the
        # dtype the read materialises — `StringDType` for `string`, `<U…` for
        # `fixed_length_utf32`. Numeric reads already match `_read_dtype`, so
        # this is a no-op copy-wise for them.
        return cast_to_read_dtype(out, self._read_dtype)
