"""A lazy xarray index that reads its coordinate on first use.

By default `xr.open_datatree(engine="rustytree")` pre-fetches every 1-D
dimension coordinate and xarray builds a `PandasIndex` for each, which on a
store with hundreds of groups is most of the open time, although a session
usually selects on one or two coordinates.

With ``lazy_indexes=True`` the backend attaches a `LazyIndex` to each
dimension coordinate instead. It holds only the lazy coordinate variable. The
first operation that needs real index values (`.sel`, alignment, concat,
`ds.indexes`) reads the coordinate once, builds the `PandasIndex` it stands
for and delegates to it from then on. Positional selection (`.isel`), `copy`
and `repr` never read.

A coordinate inherited through a DataTree shares one `LazyIndex`, so a
parent's coordinate is read once for all its children. Only a coordinate
stored once, at the level the children inherit from, stays unread at open: a
child group that stores its own copy of an ancestor's dimension coordinate has
both copies read at open, because two different `LazyIndex` objects are
compared by value, by DataTree's parent/child alignment check on a tree open
and by the merge of the ancestors' Datasets (``include_ancestor_coords``) on a
literal ``group=`` subtree open.

The coordinate's one cached read is shared by the Dataset, its copies, the
index and every DataTree node that inherits it, so it is read-only, as an
indexed coordinate is on a default open: `_ReadOnlyCachedArray` and
`_ReadOnlyArray`, read-only versions of xarray's `MemoryCachedArray` and
`CopyOnWriteArray`, refuse writes and hand out non-writeable arrays. New
labels go in with `assign_coords`.

Limitation
----------
xarray groups indexes for alignment by their exact type. An object indexed by
a `LazyIndex` therefore aligns with one indexed by a `PandasIndex` on the same
coordinate only when the labels are equal; when a join is needed, xarray
raises ``AlignmentError: conflicting indexes``. Every operation here returns a
`LazyIndex`, which keeps all objects derived from one lazy open mutually
compatible. For the same reason `Dataset.identical` is False against a default
open while `Dataset.equals` is True.

The same rule catches two more operations. `Dataset.reindex` and
`DataArray.reindex` to labels other than the current ones (a subset, new
labels, ``method="nearest"``, ``fill_value``) raise ``AlignmentError:
conflicting indexes`` even on one lazily indexed object, because xarray wraps
the new labels in a `PandasIndex`; so does `reindex_like` against a
`PandasIndex`-indexed object. `xr.concat` along the indexed dimension works
with a lazily indexed object first, but raises ``AttributeError: 'LazyIndex'
object has no attribute 'dim'`` with a `PandasIndex`-indexed object first.

Convert first with :func:`to_pandas_indexes` to combine with objects indexed
elsewhere or to reindex to new labels.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from xarray import Coordinates, Dataset, Variable
from xarray.core import indexing
from xarray.indexes import Index, PandasIndex

__all__ = ["LazyIndex", "attach_lazy_indexes", "to_pandas_indexes"]


_READ_ONLY_MESSAGE = (
    "lazily indexed coordinate values cannot be modified; assign new labels with assign_coords"
)


def _read_only(data: Any) -> Any:
    """Mark a numpy array non-writeable and return it.

    Parameters
    ----------
    data : Any
        A duck array read from a lazily indexed coordinate.

    Returns
    -------
    Any
        ``data``, made non-writeable when it is a numpy array.
    """
    if isinstance(data, np.ndarray):
        data.flags.writeable = False
    return data


class _RefuseWrites:
    """Make an xarray array wrapper refuse every write, without reading.

    `TypeError`, as `IndexVariable.__setitem__` raises on a default open.
    """

    __slots__ = ()

    def __setitem__(self, indexer: indexing.ExplicitIndexer, value: Any) -> None:
        raise TypeError(_READ_ONLY_MESSAGE)

    def _oindex_set(self, indexer: indexing.OuterIndexer, value: Any) -> None:
        raise TypeError(_READ_ONLY_MESSAGE)

    def _vindex_set(self, indexer: indexing.VectorizedIndexer, value: Any) -> None:
        raise TypeError(_READ_ONLY_MESSAGE)


class _ReadOnlyArray(_RefuseWrites, indexing.ExplicitlyIndexedNDArrayMixin):
    """Read-only wrapper around a lazily indexed coordinate's backend array.

    It stands where xarray puts `CopyOnWriteArray`, under the cache: every
    read comes back non-writeable, selections stay wrapped, and a deep copy
    shares the backend array instead of copying it. It also guards the
    copies `Variable.copy` makes, which re-wrap this array in a plain
    `MemoryCachedArray`.

    Parameters
    ----------
    array : Any
        The backend array of the coordinate variable.
    """

    __slots__ = ("array",)

    def __init__(self, array: Any) -> None:
        self.array = indexing.as_indexable(array)

    def get_duck_array(self) -> Any:
        return _read_only(self.array.get_duck_array())

    async def async_get_duck_array(self) -> Any:
        return _read_only(await self.array.async_get_duck_array())

    def _oindex_get(self, indexer: indexing.OuterIndexer) -> _ReadOnlyArray:
        return type(self)(indexing._wrap_numpy_scalars(self.array.oindex[indexer]))

    def _vindex_get(self, indexer: indexing.VectorizedIndexer) -> _ReadOnlyArray:
        return type(self)(indexing._wrap_numpy_scalars(self.array.vindex[indexer]))

    def __getitem__(self, indexer: indexing.ExplicitIndexer) -> _ReadOnlyArray:
        self._check_and_raise_if_non_basic_indexer(indexer)
        return type(self)(indexing._wrap_numpy_scalars(self.array[indexer]))

    def transpose(self, order: Any) -> _ReadOnlyArray:
        return type(self)(self.array.transpose(order))

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> _ReadOnlyArray:
        return type(self)(self.array)


class _ReadOnlyCachedArray(_RefuseWrites, indexing.MemoryCachedArray):
    """`MemoryCachedArray` whose one cached read can never be written.

    That read is shared by the Dataset, its copies, the index and every
    DataTree node that inherits the coordinate. Writes raise, and the cached
    array is marked non-writeable again on every access, which also covers a
    cache revived by a pickle protocol that drops numpy's writeable flag.
    Selections keep this type (`MemoryCachedArray` builds them with
    ``type(self)``).
    """

    __slots__ = ()

    def get_duck_array(self) -> Any:
        return _read_only(super().get_duck_array())

    async def async_get_duck_array(self) -> Any:
        return _read_only(await super().async_get_duck_array())


def _resolve(index: Index) -> Index:
    """Return the real index behind ``index``, building it if it is lazy.

    Parameters
    ----------
    index : Index
        Any xarray index.

    Returns
    -------
    Index
        ``index.materialize()`` for a `LazyIndex`, otherwise ``index``.
    """
    return index.materialize() if isinstance(index, LazyIndex) else index


def _wrap(index: PandasIndex | None) -> LazyIndex | None:
    """Wrap an already-built `PandasIndex` so a result stays a `LazyIndex`.

    Parameters
    ----------
    index : PandasIndex or None
        The index an operation of the real index returned.

    Returns
    -------
    LazyIndex or None
        A loaded `LazyIndex` around ``index``, or None when ``index`` is None.
    """
    if index is None:
        return None
    wrapped = LazyIndex(None, index.index.name)
    wrapped._real = index
    return wrapped


class LazyIndex(Index):
    """Stand-in for the default `PandasIndex` of a 1-D dimension coordinate.

    Parameters
    ----------
    variable : Variable or None
        The 1-D coordinate variable, normally still lazy. None only for an
        instance that wraps an index that is already built.
    name : Hashable
        The coordinate name, which is also its dimension name.
    """

    def __init__(self, variable: Variable | None, name: Hashable) -> None:
        self._variable = variable
        self._name = name
        self._real: PandasIndex | None = None

    @property
    def loaded(self) -> bool:
        """Whether the coordinate has been read and the real index built."""
        return self._real is not None

    def materialize(self) -> PandasIndex:
        """Read the coordinate once and return the `PandasIndex` it stands for.

        Not locked: two threads racing here both build an equal index and one
        result wins. That costs a duplicate read, not a wrong answer, and keeps
        the object picklable.

        Returns
        -------
        PandasIndex
            The built index, kept for every later call.
        """
        if self._real is None:
            self._real = PandasIndex.from_variables({self._name: self._variable}, options={})
        return self._real

    # -- operations that do not read the coordinate ------------------------

    def create_variables(
        self, variables: Mapping[Any, Variable] | None = None
    ) -> dict[Hashable, Variable]:
        """Return the coordinate variable this index stands for.

        ``variables`` is not passed through while unloaded: xarray hands the
        pre-selection variables here (for example from `Dataset.isel`), and
        the result must hold this index's own, possibly sliced, labels. Only
        their attrs and encoding are taken.
        """
        if self._real is not None:
            return self._real.create_variables(variables)
        # A new Variable on each call, as `PandasIndex` does: it shares the
        # cached, read-only data (and with it the one read) but owns its attrs
        # and encoding, so a copied Dataset does not alias the original's.
        var = self._variable
        source = variables.get(self._name, var) if variables else var
        return {
            self._name: Variable(
                var.dims, var._data, attrs=source.attrs, encoding=source.encoding, fastpath=True
            )
        }

    def isel(self, indexers: Mapping[Any, int | slice | np.ndarray | Variable]) -> Index | None:
        """Select positionally; reads nothing while unloaded."""
        if self._real is not None:
            return _wrap(self._real.isel(indexers))
        indexer = indexers[self._name]
        if isinstance(indexer, Variable):
            if indexer.dims != (self._name,):
                # A re-dimensioned selection cannot keep this index, as in
                # `PandasIndex.isel`.
                return None
            indexer = indexer.data
        if not isinstance(indexer, slice) and np.ndim(indexer) == 0:
            # A scalar selection drops the dimension and with it the index.
            return None
        return LazyIndex(self._variable[indexer], self._name)

    def rename(self, name_dict: Mapping[Any, Hashable], dims_dict: Mapping[Any, Hashable]) -> Index:
        """Rename; reads only when the coordinate name or dimension changes."""
        if self._real is not None:
            # Once loaded the name may differ from the dimension (after
            # `rename_vars`), so only the real index can tell what changes.
            return _wrap(self._real.rename(name_dict, dims_dict))
        # Unloaded, the coordinate name is also the dimension name.
        if self._name not in name_dict and self._name not in dims_dict:
            return self
        return _wrap(self.materialize().rename(name_dict, dims_dict))

    def _copy(self, deep: bool = True, memo: dict[int, Any] | None = None) -> LazyIndex:
        """Return ``self``: immutable apart from the one-way load, so copies
        can share it, and with it the one read. `Index.copy`, `copy.copy` and
        `copy.deepcopy` all route here."""
        return self

    def _repr_inline_(self, max_width: int) -> str:
        return f"LazyIndex({'loaded' if self.loaded else 'not loaded'})"

    def __repr__(self) -> str:
        return f"<LazyIndex {self._name!r} ({'loaded' if self.loaded else 'not loaded'})>"

    # -- operations that read the coordinate and delegate ------------------

    @classmethod
    def concat(
        cls,
        indexes: Sequence[Index],
        dim: Hashable,
        positions: Iterable[Iterable[int]] | None = None,
    ) -> LazyIndex:
        """Concatenate by building each index and concatenating the results."""
        resolved = [_resolve(index) for index in indexes]
        return _wrap(PandasIndex.concat(resolved, dim, positions))  # type: ignore[arg-type]

    def to_pandas_index(self) -> Any:
        """Return the built `pandas.Index`."""
        return self.materialize().to_pandas_index()

    def sel(self, labels: dict[Any, Any], **kwargs: Any) -> Any:
        """Select by label through the built index."""
        return self.materialize().sel(labels, **kwargs)

    def equals(self, other: Index, **kwargs: Any) -> bool:
        """Compare the built indexes; True without a read for ``self``."""
        if other is self:
            return True
        if not isinstance(other, (LazyIndex, PandasIndex)):
            return False
        return self.materialize().equals(_resolve(other), **kwargs)

    def join(self, other: Index, how: str = "inner") -> LazyIndex:
        """Join the built indexes."""
        return _wrap(self.materialize().join(_resolve(other), how=how))  # type: ignore[arg-type]

    def reindex_like(self, other: Index, **kwargs: Any) -> dict[Hashable, Any]:
        """Return the indexers that reindex this index like ``other``."""
        return self.materialize().reindex_like(_resolve(other), **kwargs)  # type: ignore[arg-type]

    def roll(self, shifts: Mapping[Any, int]) -> LazyIndex | None:
        """Roll the built index."""
        return _wrap(self.materialize().roll(shifts))

    def __getitem__(self, indexer: Any) -> LazyIndex | None:
        return _wrap(self.materialize()[indexer])


def attach_lazy_indexes(ds: Dataset) -> Dataset:
    """Give every un-indexed 1-D dimension coordinate of ``ds`` a `LazyIndex`.

    These are exactly the coordinates xarray's default-index pass would index
    (``coord.dims == (name,)`` and not yet in ``ds.xindexes``), so with them
    already indexed that pass reads nothing.

    Parameters
    ----------
    ds : Dataset
        A Dataset fresh from the backend, its coordinates still lazy.

    Returns
    -------
    Dataset
        ``ds`` with a `LazyIndex` on each such coordinate, or ``ds`` itself
        when there is none.
    """
    variables = {
        name: coord.variable
        for name, coord in ds.coords.items()
        if coord.dims == (name,) and name not in ds.xindexes
    }
    if not variables:
        return ds
    # xarray's backend post-processing adds its in-memory cache only to
    # un-indexed variables, on the assumption that an indexed coordinate is
    # already in memory. These are not, so add a cache here: the coordinate
    # is then read once and the Dataset and the index share that read. Both
    # wrappers are read-only versions of xarray's `MemoryCachedArray` and
    # `CopyOnWriteArray`: the shared read must not be writable (an indexed
    # coordinate is not on a default open either), and alignment must not
    # deep-copy a backend array.
    cached = {
        name: Variable(
            var.dims,
            _ReadOnlyCachedArray(_ReadOnlyArray(var._data)),
            attrs=var.attrs,
            encoding=var.encoding,
            fastpath=True,
        )
        for name, var in variables.items()
    }
    indexes = {name: LazyIndex(var, name) for name, var in cached.items()}
    return ds.assign_coords(Coordinates(coords=cached, indexes=indexes))


def to_pandas_indexes(ds: Dataset) -> Dataset:
    """Replace every `LazyIndex` of ``ds`` with the `PandasIndex` it stands for.

    Reads each lazily indexed coordinate. Use it before combining ``ds`` with
    objects that carry ordinary indexes on the same coordinates.

    Parameters
    ----------
    ds : Dataset
        A Dataset that may carry `LazyIndex` objects.

    Returns
    -------
    Dataset
        A Dataset indexed by `PandasIndex` objects, or ``ds`` itself when it
        has no `LazyIndex`.
    """
    lazy = {name: index for name, index in ds.xindexes.items() if isinstance(index, LazyIndex)}
    if not lazy:
        return ds
    indexes = {name: index.materialize() for name, index in lazy.items()}
    variables: dict[Hashable, Variable] = {}
    for name, index in indexes.items():
        # Pass the current variable so its attrs and encoding carry over.
        variables.update(index.create_variables({name: ds.variables[name]}))
    # Dropping first keeps each coordinate in its place; assigning over the
    # LazyIndex directly moves the replaced coordinates after the others.
    return ds.drop_indexes(list(lazy)).assign_coords(Coordinates(coords=variables, indexes=indexes))
