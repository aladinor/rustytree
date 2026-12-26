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
    # One comparison pass for the usual key, ascending already (the
    # positions of a boolean mask); then the bounds from its ends, not two
    # more passes.
    ascending = _strictly_increasing(key)
    low, high = (int(key[0]), int(key[-1])) if ascending else (int(key.min()), int(key.max()))
    key = _in_axis(key, axis, dim_size, low, high)
    if low < 0:
        ascending = _strictly_increasing(key)
    order = None
    if not ascending:
        key, order = np.unique(key, return_inverse=True)
    if len(key) < 2:
        return key, order, 1
    return key, order, _even_step(key)


#: How many differences `_even_step` takes at once, so that it holds a block
#: of them, not 9 bytes per position (#206).
_SPACING_BLOCK = 1 << 16


def _even_step(key: np.ndarray) -> int | None:
    """The spacing of the strictly increasing `int64` positions `key` (two
    or more) when it is even, else None.

    Evenly spaced positions span `step * (n - 1)`: checked first, in O(1),
    so a dense uneven key (a boolean mask) costs no further pass. For a
    step of 1 that is the whole check, since `n` strictly increasing
    integers that span `n - 1` are consecutive: a mask of a whole block, or
    of everything, costs no pass either. A longer step is checked block by
    block, each block's differences freed before the next.
    """
    step = int(key[1] - key[0])
    if int(key[-1] - key[0]) != step * (len(key) - 1):
        return None
    if step == 1:
        return step
    for start in range(0, len(key) - 1, _SPACING_BLOCK):
        # `+ 1`: each block's last position starts the next block, so the
        # difference across the boundary is checked too.
        if not (np.diff(key[start : start + _SPACING_BLOCK + 1]) == step).all():
            return None
    return step


def _in_axis(key: np.ndarray, axis: int, dim_size: int, low: int, high: int) -> np.ndarray:
    """The integer `key`, whose least and greatest positions are `low` and
    `high`, as `int64` positions inside `axis` (of length `dim_size`):
    negative ones count from the end, and one outside the axis raises
    `IndexError`, as NumPy indexing does."""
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
    return key


def _strictly_increasing(key: np.ndarray) -> bool:
    """Whether every element of the 1-D `key` is greater than the one before."""
    return bool((key[1:] > key[:-1]).all())


def _span(low: int, high: int, step: int) -> tuple[tuple[int, int], int]:
    """The range and step `read_subset` reads for the positions `low, low +
    step, ..., high` (ascending, `high - low` a multiple of `step`): from
    `low` to `high` inclusive, one position a plain one-element range."""
    return (low, high + 1), step if high > low else 1


def _axis_read(
    selected: np.ndarray, step: int | None, dim_size: int
) -> tuple[tuple[int, int], int, np.ndarray | None]:
    """How `read_subset` reads the distinct ascending positions `selected`
    along an axis of length `dim_size` (`_sorted_positions`, which gives
    their `step` when they are evenly spaced): its range and step, and the
    positions it passes as `positions=`, or None. One position, or evenly
    spaced ones, are a stepped range; any other list is read as its
    positions, which stand in for the range and step of the axis, and which
    Rust takes as the `uint64` view of the array, with no copy and no Python
    object per position."""
    if len(selected) == 0:
        return (0, 0), 1, None
    if step is not None:
        span, step = _span(int(selected[0]), int(selected[-1]), step)
        return span, step, None
    return (0, dim_size), 1, np.ascontiguousarray(selected).view(np.uint64)


def _point_positions(key: np.ndarray, axis: int, dim_size: int) -> np.ndarray:
    """The positions an integer-array `key` gives the points along `axis`
    (of length `dim_size`), in its order, as the contiguous `uint64` array
    `read_subset(points=)` takes. Negative positions count from the end, and
    a position outside the axis raises `IndexError`, as NumPy indexing does.
    `key` is an integer array (`_arrayized` checks it).
    """
    if key.size:
        key = _in_axis(key, axis, dim_size, int(key.min()), int(key.max()))
    return np.ascontiguousarray(key, dtype=np.int64).view(np.uint64)


def _arrayized(key: tuple[Any, ...], shape: tuple[int, ...]) -> list[np.ndarray]:
    """The entries of a vectorized `key` on an array of `shape` as integer
    arrays of one number of dimensions that broadcast together, as xarray's
    `_arrayize_vectorized_indexer` makes them: the arrays' own dimensions
    (padded on the left to the longest), then one per slice, in order. An
    integer is a 0-D array. Empty when `key` holds no array or integer.
    """
    if not any(isinstance(entry, np.ndarray | int | np.integer) for entry in key):
        return []
    if len(key) != len(shape):
        raise IndexError(f"expected {len(shape)} key entries, got {len(key)}")
    key = tuple(entry if isinstance(entry, slice) else np.asarray(entry) for entry in key)
    for axis, entry in enumerate(key):
        if isinstance(entry, np.ndarray) and entry.dtype.kind not in "iu":
            raise IndexError(f"positions along axis {axis} must be integers, got {entry.dtype}")
    ndim = max(entry.ndim for entry in key if isinstance(entry, np.ndarray))
    slices = sum(isinstance(entry, slice) for entry in key)
    arrays = []
    seen = 0
    for entry, size in zip(key, shape, strict=True):
        if isinstance(entry, slice):
            dims = (1,) * (ndim + seen) + (-1,) + (1,) * (slices - seen - 1)
            arrays.append(np.arange(*entry.indices(size)).reshape(dims))
            seen += 1
        else:
            arrays.append(entry.reshape((1,) * (ndim - entry.ndim) + entry.shape + (1,) * slices))
    return arrays


def _varying_dims(array: np.ndarray) -> list[int]:
    """The dimensions along which `array` holds more than one value,
    ascending. A dimension of a broadcast view (stride 0) holds one; one
    whose first two slices differ holds more; any other is compared whole.
    """
    dims = []
    for dim, size in enumerate(array.shape):
        if size < 2 or array.strides[dim] == 0:
            continue
        first = array[(slice(None),) * dim + (slice(0, 1),)]
        second = array[(slice(None),) * dim + (slice(1, 2),)]
        if not np.array_equal(first, second) or not (array == first).all():
            dims.append(dim)
    return dims


def _point_axes(varying: list[list[int]]) -> set[int]:
    """The axes whose key arrays select points: those that share a varying
    dimension with another axis's array, directly or through others (one
    group of points, also when there are several such groups). Any other
    axis selects positions of its own, whatever the others select."""
    parent = list(range(len(varying)))

    def root(axis: int) -> int:
        while parent[axis] != axis:
            axis = parent[axis]
        return axis

    owner: dict[int, int] = {}
    for axis, dims in enumerate(varying):
        for dim in dims:
            if dim in owner:
                parent[root(axis)] = root(owner[dim])
            else:
                owner[dim] = axis
    roots = [root(axis) for axis in range(len(varying))]
    return {axis for axis in range(len(varying)) if roots.count(roots[axis]) > 1}


def _along(array: np.ndarray, dims: list[int], shape: tuple[int, ...]) -> np.ndarray:
    """`array`, which holds one value along every dimension but `dims`
    (ascending), as an array over `dims` alone, of the broadcast `shape`
    along them (a view)."""
    index = tuple(slice(None) if dim in dims else 0 for dim in range(array.ndim))
    return np.broadcast_to(array[index], tuple(shape[dim] for dim in dims))


class RustyBackendArray(BackendArray):
    """Lazy view over a Rust-side `ZarrsArrayHandle`.

    The handle is opened once during the walk (so shape and dtype are
    cached cheaply); this wrapper only fetches chunk bytes when xarray
    indexes into it. Basic keys go through xarray's
    `explicit_indexing_adapter` with ``IndexingSupport.OUTER``, and outer
    keys straight to `_raw_indexing_method` (#206):
    `ZarrsArrayHandle.read_subset` reads, along each axis, a range (stepped
    or not) or a list of positions, and every combination of one selected
    position per axis, as zarr-python's orthogonal indexing does (#162);
    xarray hands over a boolean mask as its positions. A vectorized
    (pointwise) key is read by `_vectorized_indexing_method` (#176), which
    passes its points as `read_subset(points=)`: only the chunks holding a
    point are read, as zarr-python's `vindex` reads them, where the
    adapter would read the outer selection of the positions the key names
    along each axis and pick the points from it in memory.
    """

    __slots__ = ("_handle", "shape", "dtype", "_read_dtype", "_pickle_refusal")

    def __init__(
        self,
        handle: Any,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: np.dtype | None = None,
        read_dtype: np.dtype | None = None,
        pickle_refusal: str | None = None,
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
        pickle_refusal : str, optional
            Why this array must not be pickled, when the Rust core gave a
            reason of its own with the handle (an icechunk repository opened
            from an ``s3://`` URL with static keys, #289): pickling the
            array raises ``ValueError`` with this text. The handle of such
            an array refuses to pickle too; this says why.
        """
        self._handle = handle
        self._pickle_refusal = pickle_refusal
        self.shape = tuple(handle.shape) if shape is None else shape
        # `dtype` is what the Variable declares; `_read_dtype` is what the read
        # materialises, the same dtype for every array. Variable-length `string`
        # is declared and read as numpy-2 `StringDType`, as `engine="zarr"`
        # declares it; `backend.py` sets `encoding["dtype"]` to it so xarray's
        # CF decoding keeps it instead of converting it to `object`.
        self.dtype = np.dtype(handle.dtype) if dtype is None else dtype
        self._read_dtype = np.dtype(handle.read_dtype) if read_dtype is None else read_dtype

    def __reduce_ex__(self, protocol: Any) -> Any:
        # Refused before pickle reaches the handle, whose own refusal does
        # not know why it carries no way to reopen its store. This only
        # words the error: the handle refuses on its own, so no secret
        # depends on this method.
        if self._pickle_refusal is not None:
            raise ValueError(self._pickle_refusal)
        return super().__reduce_ex__(protocol)

    def __setstate__(self, state: Any) -> None:
        # The default for a class with slots, plus the slot a pickle made
        # by an older rustytree does not hold.
        self._pickle_refusal = None
        for name, value in state[1].items():
            setattr(self, name, value)

    def __copy__(self) -> RustyBackendArray:
        # `copy.copy` would otherwise go through `__reduce_ex__` and take a
        # refusal to pickle for a refusal to copy.
        return type(self)(
            self._handle,
            shape=self.shape,
            dtype=self.dtype,
            read_dtype=self._read_dtype,
            pickle_refusal=self._pickle_refusal,
        )

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.ndarray:
        # A vectorized (pointwise) key is read here, point by point, as
        # zarr-python's `vindex` reads it (#176). An outer key goes straight
        # to `_raw_indexing_method`, which reads any outer key itself: the
        # adapter would first copy its arrays of positions and take their
        # differences (#206; the memory of a read of positions in
        # docs/architecture.md). A basic key (integers and slices) goes
        # through the adapter.
        if isinstance(key, indexing.VectorizedIndexer):
            return self._vectorized_indexing_method(key.tuple)
        if isinstance(key, indexing.OuterIndexer):
            return self._raw_indexing_method(key.tuple)
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.OUTER,
            self._raw_indexing_method,
        )

    def _vectorized_indexing_method(self, key: tuple[Any, ...]) -> np.ndarray:
        """Read a vectorized key: `np.ndarray.vindex` semantics, as xarray's
        `VectorizedIndexer` defines them.

        `key` holds one entry per dimension: an integer array (all of them
        broadcast together; xarray hands over arrays of the result's shape)
        or a slice (whose dimension goes after the broadcast ones). The
        result has the broadcast shape, then the slices' lengths.

        The key is split by what varies with what. An array that varies along
        result dimensions no other array varies along selects positions of
        its own dimension, whatever the others select: it is read as a list
        of positions, as an outer key is. Arrays that vary together select
        points: they are read as points (`read_subset(points=)`), which
        fetches only the chunks holding one, as zarr-python's `vindex` does.
        A dimension along which no array varies is a broadcast copy.
        """
        arrays = _arrayized(key, self.shape)
        if not arrays:
            return self._raw_indexing_method(key)
        shape = np.broadcast_shapes(*(array.shape for array in arrays))
        if 0 in shape:
            # Nothing selected and nothing read. As in NumPy, the positions
            # are checked unless the arrays themselves select nothing (an
            # empty slice beside them does not spare them).
            entries = {
                axis: np.asarray(k) for axis, k in enumerate(key) if not isinstance(k, slice)
            }
            if 0 not in np.broadcast_shapes(*(entry.shape for entry in entries.values())):
                for axis, entry in entries.items():
                    _point_positions(entry, axis, self.shape[axis])
            return np.empty(shape, dtype=self._read_dtype)
        varying = [_varying_dims(array) for array in arrays]
        point_axes = _point_axes(varying)
        point_dims = sorted({dim for axis in point_axes for dim in varying[axis]})
        ndim = len(self.shape)
        ranges: list[tuple[int, int]] = [(0, size) for size in self.shape]
        steps = [1] * ndim
        positions: list[np.ndarray | None] = [None] * ndim
        points: list[np.ndarray | None] = [None] * ndim
        # Per axis that is not a point axis: its result dimensions and, when
        # its positions were sorted or repeat, where each comes from.
        others: list[tuple[list[int], np.ndarray | None]] = []
        # How many positions each of those axes reads.
        lengths: list[int] = []
        for axis, (array, dims, dim_size) in enumerate(
            zip(arrays, varying, self.shape, strict=True)
        ):
            if axis in point_axes:
                points[axis] = _point_positions(
                    _along(array, point_dims, shape).ravel(), axis, dim_size
                )
                continue
            selected, order, step = _sorted_positions(
                _along(array, dims, shape).ravel(), axis, dim_size
            )
            ranges[axis], steps[axis], positions[axis] = _axis_read(selected, step, dim_size)
            others.append((dims, order))
            lengths.append(len(selected))
        flat = self._handle.read_subset(
            ranges, steps, positions=positions, points=points if point_axes else None
        )
        # The read: one row per point (in the order of `point_dims`, row-major),
        # then the other axes, each as long as its read positions.
        out = flat.reshape([shape[dim] for dim in point_dims] + lengths)
        # Each other axis back to its result dimensions, in the key's order,
        # last first so the earlier ones keep their place.
        first = len(point_dims)
        for index in reversed(range(len(others))):
            dims, order = others[index]
            at = first + index
            dims_shape = tuple(shape[dim] for dim in dims)
            if order is None:
                out = out.reshape(out.shape[:at] + dims_shape + out.shape[at + 1 :])
            else:
                out = np.take(out, order.reshape(dims_shape), axis=at)
        held = point_dims + [dim for dims, _ in others for dim in dims]
        # Result dimensions no array varies along: a broadcast copy.
        missing = [dim for dim in range(len(shape)) if dim not in held]
        out = out.reshape(out.shape + (1,) * len(missing))
        out = out.transpose(np.argsort(held + missing))
        if out.shape != shape:
            out = np.broadcast_to(out, shape).copy()
        return cast_to_read_dtype(out, self._read_dtype)

    def _raw_indexing_method(self, key: tuple[Any, ...]) -> np.ndarray:
        # `key` is a tuple, one entry per dimension, each one of:
        #   - int    (collapse this axis)
        #   - slice  (any step: `explicit_indexing_adapter` passes a
        #            `BasicIndexer`'s slices through with their step, so
        #            `isel(t=slice(None, None, 2))`, `thin` and dask's fused
        #            chunk reads arrive here stepped; the adapter rewrites a
        #            negative step into a positive-step slice plus an
        #            in-memory reversal, but an `OuterIndexer`'s slices
        #            arrive as they are (`__getitem__`), with any step)
        #   - 1-D integer ndarray  (positions along this axis, from an
        #            `OuterIndexer`: `isel(t=[0, 63])`, or the positions of a
        #            boolean mask, which ascend; a list's may repeat, count
        #            from the end or come in any order)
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
                span, step, positions[axis] = _axis_read(selected, step, dim_size)
                ranges.append(span)
                steps.append(step)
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
