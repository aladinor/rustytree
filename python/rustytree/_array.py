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
    """Cast `arr` to the dtype its read actually materialises, if it doesn't
    already match. A no-op (`astype(..., copy=False)` skips the copy when the
    dtype already matches) for every dtype except vlen `string` (declared
    `object`, read as `StringDType`) — see `RustyBackendArray.__init__`.
    Shared by the lazy read path below and the eager path in `backend.py`,
    which both need the same declared-dtype/read-dtype reconciliation.
    """
    return arr.astype(read_dtype, copy=False)


class RustyBackendArray(BackendArray):
    """Lazy view over a Rust-side `ZarrsArrayHandle`.

    The handle is opened once during the walk (so shape and dtype are
    cached cheaply); this wrapper only fetches chunk bytes when xarray
    indexes into it. We advertise ``IndexingSupport.BASIC`` because
    `ZarrsArrayHandle.read_subset` accepts hyperrectangular slabs only;
    fancy indexing (boolean masks, integer arrays) is handled by
    xarray's `explicit_indexing_adapter`, which translates fancy indices
    into a sequence of basic reads.
    """

    __slots__ = ("_handle", "shape", "dtype", "_read_dtype")

    def __init__(self, handle: Any) -> None:
        self._handle = handle
        self.shape = tuple(handle.shape)
        # `dtype` is what the Variable declares; `_read_dtype` is what the read
        # materialises. They differ only for variable-length `string`: declared
        # `object`, read as numpy-2 `StringDType` — mirroring `engine="zarr"`,
        # whose vlen-string variable is `object` while its values are
        # `StringDType`. Declaring `object` is load-bearing: xarray's CF-decode
        # flattens a `StringDType`-declared variable's values to `object`.
        self.dtype = np.dtype(handle.dtype)
        self._read_dtype = np.dtype(handle.read_dtype)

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
        # Translate every entry into an exclusive (start, stop) range and
        # remember which axes the int entries collapse so we can squeeze
        # them back out after the read. A stepped slice reads the unit-step
        # range covering its selected positions; the step is applied to the
        # returned array (`post_key`), so `read_subset` keeps its
        # `(start, stop)` contract and the gaps inside the range are read.
        ranges: list[tuple[int, int]] = []
        post_key: list[slice] = []
        squeeze_axes: list[int] = []
        stepped = False
        for axis, (entry, dim_size) in enumerate(zip(key, self.shape, strict=True)):
            if isinstance(entry, slice):
                start, stop, step = entry.indices(dim_size)
                if step == 1:
                    # A reversed slice is empty, not an error (`a[5:3] == []`).
                    # Normalised here on purpose: `read_subset` keeps a
                    # stricter `start <= stop` contract so a malformed range
                    # from any other caller still raises.
                    ranges.append((start, max(start, stop)))
                    post_key.append(slice(None))
                    continue
                selected = range(start, stop, step)
                if not selected:
                    # Empty: `read_subset` answers a `start == stop` range
                    # without fetching a chunk.
                    ranges.append((0, 0))
                    post_key.append(slice(None))
                    continue
                # `selected[0]` and `selected[-1]` are the first and last
                # positions (descending for a negative step); the covering
                # range spans both, and since its length minus one is a
                # multiple of the step, `[::step]` on it lands exactly on
                # every selected position in order.
                low, high = sorted((selected[0], selected[-1]))
                ranges.append((low, high + 1))
                post_key.append(slice(None, None, step))
                stepped = True
            else:
                # Integer index — clamp into a single-element slab and
                # mark the axis for squeezing.
                idx = int(entry)
                if idx < 0:
                    idx += dim_size
                ranges.append((idx, idx + 1))
                post_key.append(slice(None))
                squeeze_axes.append(axis)

        flat = self._handle.read_subset(ranges)
        out_shape = tuple(stop - start for start, stop in ranges)
        out = flat.reshape(out_shape)
        if stepped:
            out = out[tuple(post_key)]
        if squeeze_axes:
            out = out.squeeze(axis=tuple(squeeze_axes))
        # String-like dtypes come back from Rust as an `object` array of Python
        # `str` (the `numpy` crate can only build `object` arrays); cast to the
        # dtype the read materialises — `StringDType` for `string`, `<U…` for
        # `fixed_length_utf32`. Numeric reads already match `_read_dtype`, so
        # this is a no-op copy-wise for them.
        out = cast_to_read_dtype(out, self._read_dtype)
        if stepped and np.may_share_memory(out, flat):
            # Still a strided view of the read (every numeric dtype; the string
            # casts above already built a new buffer): copy it, so the result
            # does not pin the whole covering read, gaps included, in memory.
            out = out.copy()
        return out
