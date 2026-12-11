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


class RustyBackendArray(BackendArray):
    """Lazy view over a Rust-side `ZarrsArrayHandle`.

    The handle is opened once during the walk (so shape and dtype are
    cached cheaply); this wrapper only fetches chunk bytes when xarray
    indexes into it. We advertise ``IndexingSupport.BASIC`` because
    `ZarrsArrayHandle.read_subset` accepts slabs only, stepped or not;
    fancy indexing (boolean masks, integer arrays) is handled by
    xarray's `explicit_indexing_adapter`, which translates fancy indices
    into a sequence of basic reads.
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
            indexing.IndexingSupport.BASIC,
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
        # Translate every entry into an exclusive (start, stop) range and a
        # positive step, and remember which axes the int entries collapse so
        # we can squeeze them back out after the read. A stepped slice becomes
        # the range from its lowest to its highest selected position with the
        # step's magnitude: `read_subset` reads only the selected positions,
        # fetching only the chunks that hold one, so the gaps between them
        # are neither fetched nor allocated. A negative step selects the same
        # positions in reverse, so its axis is reversed after the read.
        ranges: list[tuple[int, int]] = []
        steps: list[int] = []
        reversed_axes: list[int] = []
        squeeze_axes: list[int] = []
        for axis, (entry, dim_size) in enumerate(zip(key, self.shape, strict=True)):
            if isinstance(entry, slice):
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
                low, high = sorted((selected[0], selected[-1]))
                ranges.append((low, high + 1))
                if len(selected) == 1:
                    steps.append(1)
                    continue
                steps.append(abs(step))
                if step < 0:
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

        if all(step == 1 for step in steps):
            flat = self._handle.read_subset(ranges)
        else:
            flat = self._handle.read_subset(ranges, steps)
        out_shape = tuple(
            len(range(start, stop, step)) for (start, stop), step in zip(ranges, steps, strict=True)
        )
        out = flat.reshape(out_shape)
        if reversed_axes:
            # A view: the read holds only the selected positions, so it pins
            # no more memory than the result itself.
            out = np.flip(out, axis=tuple(reversed_axes))
        if squeeze_axes:
            out = out.squeeze(axis=tuple(squeeze_axes))
        # String-like dtypes come back from Rust as an `object` array of Python
        # `str` (the `numpy` crate can only build `object` arrays); cast to the
        # dtype the read materialises — `StringDType` for `string`, `<U…` for
        # `fixed_length_utf32`. Numeric reads already match `_read_dtype`, so
        # this is a no-op copy-wise for them.
        return cast_to_read_dtype(out, self._read_dtype)
