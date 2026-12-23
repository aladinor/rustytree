"""A lazy xarray index that reads its coordinate on first use.

By default `xr.open_datatree(engine="rustytree")` pre-fetches every 1-D
dimension coordinate and xarray builds a `PandasIndex` for each, which on a
store with hundreds of groups is most of the open time, although a session
usually selects on one or two coordinates.

With ``lazy_indexes=True`` the backend attaches a `LazyIndex` to each
dimension coordinate instead (on a tree open, a shadowed one loses it
again before the tree is built, below). The first operation that needs real labels
(`.sel`, alignment, concat, `ds.indexes`, ``.values``, or using the labels
of a selection) reads the coordinate, once. The `PandasIndex` the
`LazyIndex` stands for is built from that read when an index operation
first needs it (`.sel`, alignment, concat, `ds.indexes`:
`LazyIndex.materialize`), and serves every later call; ``loaded`` says
whether it was built, not whether the coordinate was read, so it stays
False after ``.values`` alone. Positional selection (`.isel` with a slice of any step, an integer, an
integer array or a multi-dimensional key), `copy`, `chunk`, pickling and
`repr` never read, except a dask (or other non-numpy) array indexer, which
reads the coordinate at the selection and indexes it in memory, as a default
open does. A key that selects nothing reads nothing, whatever its kind,
except a dask array of unknown (NaN) length, whose emptiness is known only by
computing it. A coordinate whose values are
already in memory when the index is attached is never read again: its
`LazyIndex` builds from those values. (No coordinate is in memory after a
lazy open: the walk pre-fetches nothing with ``lazy_indexes=True``, vlen
string coordinates included.)

A coordinate inherited through a DataTree shares one `LazyIndex`, so a
parent's coordinate is read once for all its children. On a tree open, only a
coordinate stored once, at the level the children inherit from, stays unread
at open: a child group that stores its own copy of an ancestor's dimension
coordinate has both copies read at open, because DataTree's parent/child
alignment check compares two different `LazyIndex` objects by value. A
literal ``group=`` subtree open merges the ancestors' Datasets before the
indexes are attached, as a default open merges them, and reads neither. The
other exception is a shadowed coordinate, an ancestor's coordinate named
like a descendant's own variable on other dimensions (#152): it gets its
`LazyIndex` with the rest, and the backend drops it again before the tree is
built, putting back the unread backend variable (`unindexed_coordinate`).
With the default ``create_default_indexes=True`` xarray's default-index pass
then indexes it, and reads it, as on a default open; with ``False`` it stays
un-indexed and unread, as with ``engine="zarr"``.

Mechanism
---------
The coordinate is a real `xarray.IndexVariable`, as on a default open, and the
laziness lives inside its data object. That data object is a
`PandasIndexingAdapter` subclass (`_LazyIndexingAdapter`) whose
``pandas.Index`` is read from the store on first access (or taken as it is
when the values are already in memory), through a `_LazyLabels` holder shared
by the Dataset's coordinate, its copies, the `LazyIndex` and every DataTree
node that inherits the coordinate, so all of them see one read.

Selections follow one rule. A positional selection taken before the read
never reads its own range: it keeps a reference to the coordinate's label
holder and the selected positions (a selection of a selection composes the
two keys into positions of the coordinate). When its labels are first needed,
the whole coordinate is read once (the shared read) and the selection is
taken from those labels in memory, as a default open selects from its
in-memory index. A selection that keeps every label simply shares the
parent's holder. So after the read the values, dtype, index type and ``.sel``
results of the coordinate and of every selection of it are a default open's,
for every dtype and decoding option: xarray decides the decoded dtype of a CF
time (``datetime64`` or cftime dates, and the resolution of a ``datetime64``
or ``timedelta64``) from all the values it decodes, and here it always
decodes all of them. The cost: the first use of a slice of an unread
coordinate reads the whole coordinate (once), not only the selected range.

Before its read the coordinate reports a dtype predicted from metadata
(`_read_dtype`), and so do its selections; an empty selection taken before
the read is built from that prediction (a `CFTimeIndex` where a read is
predicted to give cftime dates, `_reads_cftime`) until the read, and then
follows the read too. The prediction differs from what the read gives where
the decoded dtype depends on the stored values (``docs/usage/lazy.md``, *Lazy
indexes*); once read, everything reports the read labels.

Because the coordinate is an `IndexVariable`, xarray's own rules apply to
it: its values cannot be written (``ds["x"][0] = v`` raises `TypeError`,
``ds["x"].values = v`` raises `ValueError`, the array ``.values`` returns is
read-only under pandas >= 3; under pandas 2 a write into it is accepted on
every engine), a lazily indexed coordinate is never turned into a dask
array (`Dataset.chunk`, ``open_dataset(chunks=...)``), and copies share the
immutable index. New
labels go in with `assign_coords`.

A few xarray operations need the labels themselves and so read the
coordinate (once, like every other read): `Dataset.equals` and
`Variable.equals` compare the indexes, `dask.base.tokenize` hashes them, and
`load`, `compute` and `xr.load_dataset` read them so the result no longer
depends on the store.

xarray internals
----------------
Tested with xarray 2026.12.0. Besides the public `xarray.indexes.Index` and
`PandasIndex` API, the design uses these non-public parts of xarray, all
from ``xarray.core.indexing`` unless named otherwise:

- ``PandasIndexingAdapter``, the data object of every `IndexVariable`:
  `_LazyIndexingAdapter` subclasses it, overrides its ``array`` slot and its
  ``dtype``, ``shape``, ``nbytes``, ``_in_memory``, ``_index_get`` (which its
  ``__getitem__``, ``_oindex_get`` and ``_vindex_get`` call),
  ``__array__``, ``transpose``, ``copy``, ``_repr_inline_`` and
  ``__repr__``, sets its ``_dtype`` slot, and relies on the base
  ``_index_get`` (and its ``_convert_scalar``) to select from read labels as
  a default open does; its constructor builds every in-memory index
  (`_to_index`);
- `xarray.IndexVariable` (subclassed by `_LazyIndexVariable`, whose ``load``
  is a no-op there), its ``fastpath=True`` constructor, and
  ``Variable._data`` and ``Variable._in_memory``;
- ``LazilyIndexedArray`` (the layer `_read_dtype` looks through to reach the
  backend array);
- ``ExplicitlyIndexedNDArrayMixin`` (the base of `_LabelsAt`, with its
  ``vindex``), ``NumpyIndexingAdapter``, ``MemoryCachedArray`` and
  ``CopyOnWriteArray`` (around a scalar or multi-dimensional selection, as
  xarray wraps a lazy backend variable), and the ``ExplicitIndexer``,
  ``BasicIndexer`` and ``VectorizedIndexer`` classes;
- the `Index` hooks ``_copy`` and ``_repr_inline_``;
- xarray's CF time decoding moving a decoded coordinate's ``units`` into its
  ``encoding`` (`_reads_cftime` reads it there; if that changes, an empty
  selection of a cftime coordinate used before the read is a plain
  `pandas.Index` until the read, and nothing raises).

No CF decoding internal is used: the selections never depend on how xarray
decodes, since they always take their labels from a whole-coordinate decode.

Limitation
----------
xarray aligns indexes by their exact type, and every operation here returns a
`LazyIndex` so that objects from one lazy open stay compatible; in exchange,
a join with a `PandasIndex`-indexed object, `reindex` to new labels and a
concat that starts from a `PandasIndex`-indexed object fail, and
`Dataset.identical` is False against a default open. :func:`to_pandas_indexes`
converts back. ``docs/usage/lazy.md`` (section *Lazy indexes*) is the full
statement.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from xarray import CFTimeIndex, Coordinates, Dataset, IndexVariable, Variable
from xarray.core import indexing
from xarray.indexes import Index, PandasIndex

from rustytree._array import RustyBackendArray

__all__ = ["LazyIndex", "attach_lazy_indexes", "to_pandas_indexes"]


def _read_dtype(var: Variable) -> np.dtype:
    """The dtype a read of ``var`` produces, found without reading it.

    `RustyBackendArray` declares the dtype its read gives for every dtype
    (a vlen string coordinate is declared and read as
    `numpy.dtypes.StringDType`, as with ``engine="zarr"``), so this is
    ``var.dtype``; the backend array's read dtype is looked up so that a
    declared dtype that differs from it is never reported. The backend array
    is reached through the `LazilyIndexedArray` layers around it, which never
    change the dtype; any other wrapper (a CF decoder) sets its own dtype, so
    ``var.dtype`` is kept.

    Parameters
    ----------
    var : Variable
        A coordinate variable fresh from the backend.

    Returns
    -------
    numpy.dtype
        The dtype the coordinate's labels have once read.
    """
    array = var._data
    while isinstance(array, indexing.LazilyIndexedArray):
        array = array.array
    if isinstance(array, RustyBackendArray) and array.dtype == var.dtype:
        return array._read_dtype
    return var.dtype


def _reads_cftime(var: Variable) -> bool:
    """Whether a read of ``var`` is predicted to give cftime dates.

    xarray's CF time decoding decides at open whether a coordinate's dates
    decode to ``datetime64`` or to cftime objects, declares ``object`` for
    cftime, and moves the ``units`` (``"<unit> since <date>"``) into the
    variable's ``encoding``. So a coordinate declared ``object`` whose
    encoding holds such units is predicted to read as cftime dates. Nothing
    is read and nothing is imported from cftime. The answer only shapes an
    empty selection taken before the read (`_no_labels`); anything
    unrecognised gives False, never an error.

    On this backend default time decoding makes the decision from the
    units, calendar and ``use_cftime`` alone (xarray's
    ``CFDatetimeCoder(infer_dtype="metadata")``, see
    `rustytree.backend._time_decoding`) wherever they settle it, and from the
    first and last stored values otherwise, as a caller's
    ``CFDatetimeCoder(infer_dtype="data")`` always does. Either way it is
    only a prediction: the read decides (with metadata inference it raises
    ``ValueError`` if the values decode to another dtype), and every
    selection follows the read once it is made.

    Parameters
    ----------
    var : Variable
        A coordinate variable fresh from the backend.

    Returns
    -------
    bool
        True for a CF time coordinate declared ``object``; False otherwise,
        including ``decode_times=False``.
    """
    units = var.encoding.get("units")
    return var.dtype == np.dtype(object) and isinstance(units, str) and "since" in units


def _to_index(values: Any) -> pd.Index:
    """The `pandas.Index` xarray builds from ``values``, as a default open does.

    Parameters
    ----------
    values : array-like
        In-memory labels.

    Returns
    -------
    pandas.Index
        The labels as xarray indexes them.
    """
    return indexing.PandasIndexingAdapter(values).array


def _no_labels(dtype: np.dtype, cftime: bool = False) -> pd.Index:
    """Empty labels with the `pandas.Index` type and dtype a read would give.

    A selection that keeps no label of read labels keeps the index's type
    and dtype (pandas ``str`` for string labels, `xarray.CFTimeIndex` for
    cftime dates), while an index built from an empty array infers a plain
    ``object`` index. The index is built from one placeholder value of
    ``dtype``, as a read builds it, and then emptied; cftime labels, whose
    placeholder (None) says nothing of the dates, get an empty
    `xarray.CFTimeIndex`, which is what emptying a read one gives.

    Parameters
    ----------
    dtype : numpy.dtype
        The coordinate dtype.
    cftime : bool, default False
        Whether the labels are cftime dates (`_reads_cftime`).

    Returns
    -------
    pandas.Index
        An empty index.
    """
    if cftime:
        return CFTimeIndex([])
    return _to_index(np.empty(1, dtype=dtype))[:0]


# The positions a selection keeps, in the coordinate's labels: a `range` for
# a slice of a slice, an integer array once an array key is involved.
_Positions = range | np.ndarray


def _as_positions_array(positions: _Positions) -> np.ndarray:
    """``positions`` as an integer array (a `range` of length 0 included)."""
    if isinstance(positions, range):
        return np.arange(positions.start, positions.stop, positions.step, dtype=np.intp)
    return positions


def _as_key(positions: _Positions) -> slice | np.ndarray:
    """A key that selects exactly ``positions`` from the coordinate's labels.

    Composed positions are positions of the coordinate, in ``[0, size)``, but
    the start and stop of a composed `range` need not be: an empty
    negative-step selection can compose to ``range(-1, -1, -1)``, and a slice
    counts a negative start or stop from the end. So the slice is built from
    the positions themselves, not from the range's bounds:

    - an empty range gives an empty slice;
    - a non-empty one starts at its first position, steps by its step and
      stops one step past its last position: it selects the first, each
      position a step further, up to the last, and nothing past it (a stop
      past the end of the labels is cut to their end, which is past the
      last too);
    - for a negative step whose last position is within one step of 0, that
      stop is below 0, and a slice would count it from the end: the slice
      gets no stop, and runs down to the last position that is not below 0,
      which is the last.
    """
    if not isinstance(positions, range):
        return positions
    if not positions:
        return slice(0, 0)
    stop = positions[-1] + positions.step
    return slice(positions[0], stop if stop >= 0 else None, positions.step)


class _LazyLabels:
    """The labels of a 1-D coordinate, or of a selection of it, read lazily.

    A coordinate's holder (`of`) reads its backend variable once into a
    `pandas.Index`. A selection's holder (`select`) keeps a reference to the
    coordinate's holder and the positions it selects: when its labels are
    first needed it takes them from the coordinate's one read, in memory, so
    it never reads its own range. Every `_LazyIndexingAdapter` that stands
    for the same labels holds the same instance, so the coordinate, its
    copies, the `LazyIndex`, every DataTree node that inherits it and every
    selection of it see one read. There is no lock: two threads racing in
    `read` both build an equal index and one wins, which costs a duplicate
    read, not a wrong answer, and keeps the object picklable.

    Parameters
    ----------
    shape : tuple of int
        The shape of the labels, known from metadata.
    pending : Variable or tuple, optional
        What the labels are read from: the coordinate's unread backend
        variable, or, for a selection, ``(coordinate_holder, positions)``.
        Ignored when ``index`` is given.
    index : pandas.Index, optional
        Labels that are already in memory.
    """

    __slots__ = ("_index", "_pending", "_read_dtype", "shape")

    def __init__(
        self,
        shape: tuple[int, ...],
        pending: Variable | tuple[_LazyLabels, _Positions] | None = None,
        index: pd.Index | None = None,
    ) -> None:
        self._index = index
        self._pending = None if index is not None else pending
        self._read_dtype: np.dtype | None = None
        self.shape = shape

    @classmethod
    def of(cls, var: Variable) -> _LazyLabels:
        """The holder of the coordinate variable ``var``'s labels.

        Values already in memory (``var._in_memory``) are taken as read, so
        is a coordinate of length 0, which has no labels to read: the
        backend is never called for either.
        """
        if var._in_memory:
            return cls(var.shape, index=_to_index(var.values))
        if var.shape == (0,):
            return cls(var.shape, index=_to_index(np.empty(0, dtype=var.dtype)))
        return cls(var.shape, var)

    def _root(self) -> tuple[_LazyLabels, _Positions]:
        """The coordinate's holder and the positions these labels hold in it."""
        pending = self._pending
        if isinstance(pending, tuple):
            return pending
        return self, range(self.shape[0])

    def select(self, key: slice | np.ndarray) -> _LazyLabels:
        """The holder of a selection of these labels; reads nothing.

        Parameters
        ----------
        key : slice or numpy.ndarray
            A slice, or a 1-D integer array within bounds.

        Returns
        -------
        _LazyLabels
            A holder over the coordinate's holder and the composed positions.
        """
        root, positions = self._root()
        if isinstance(key, slice):
            selected = positions[key]
        else:
            selected = _as_positions_array(positions)[key]
        return _LazyLabels((len(selected),), (root, selected))

    def locate(self, key: int | np.ndarray) -> tuple[_LazyLabels, int | np.ndarray]:
        """The coordinate's holder and the positions in it that ``key`` picks.

        Parameters
        ----------
        key : int or numpy.ndarray
            An integer, or an integer array of any shape, within bounds.

        Returns
        -------
        tuple
            The coordinate's holder, and an integer or an integer array of
            the shape of ``key``.
        """
        root, positions = self._root()
        if isinstance(key, np.ndarray):
            return root, _as_positions_array(positions)[key]
        return root, int(positions[key])

    @property
    def unread_variable(self) -> Variable | None:
        """The coordinate's backend variable while it is unread; None once
        read, for labels in memory from the start, and for a selection."""
        pending = self._pending
        return pending if isinstance(pending, Variable) else None

    @property
    def loaded(self) -> bool:
        """Whether the labels are known without a backend read: read, in
        memory from the start, or a selection of labels that are read."""
        pending = self._pending
        if pending is None:
            return True
        return isinstance(pending, tuple) and pending[0].loaded

    @property
    def read_dtype(self) -> np.dtype | None:
        """The dtype of the values the coordinate's read gave, which is the
        dtype a default open, built from those values, reports; None until
        that read, and for labels in memory from the start."""
        if self._read_dtype is not None:
            return self._read_dtype
        pending = self._pending
        if isinstance(pending, tuple) and pending[0].loaded:
            return pending[0].read_dtype
        return None

    def read(self) -> pd.Index:
        """Return the labels, reading the coordinate once if it is unread.

        Returns
        -------
        pandas.Index
            The labels, kept for every later call.
        """
        index = self._index
        if index is not None:
            return index
        pending = self._pending
        if pending is None:  # another thread finished the read meanwhile
            return self._index
        if isinstance(pending, tuple):
            # A selection: from the coordinate's one read, in memory, as a
            # default open selects from its index.
            root, positions = pending
            index = root.read()[_as_key(positions)]
            read_dtype = root.read_dtype
        else:
            values = pending.values
            index = _to_index(values)
            read_dtype = values.dtype
        # Set before the index, so `loaded` implies a known read dtype.
        self._read_dtype = read_dtype
        self._index = index
        # Drop the store handle (or the coordinate's holder): pickles and
        # copies carry the labels from now on.
        self._pending = None
        return index


def _is_other_array(k: Any) -> bool:
    """Whether the key entry ``k`` is an array other than a numpy one (dask)."""
    return (
        not isinstance(k, (np.ndarray, np.generic)) and hasattr(k, "shape") and hasattr(k, "dtype")
    )


def _must_read_to_select(k: Any) -> bool:
    """Whether selecting with ``k`` from unread labels has to read them first.

    Only a dask (or other non-numpy) array key cannot stay lazy: it cannot be
    composed without computing it, and a default open indexes its in-memory
    labels with it, which computes it. Such a key reads the whole coordinate
    (the shared read) and indexes it in memory, as a default open does. One
    that selects nothing (`_selects_nothing`) reads nothing; callers check
    that.

    Parameters
    ----------
    k : Any
        The key along the coordinate's dimension.

    Returns
    -------
    bool
        True when the selection must read the labels.
    """
    return _is_other_array(k)


def _check_in_bounds(k: Any, size: int) -> None:
    """Raise `IndexError` for an integer key ``k`` outside ``size`` labels.

    A default open selects from its in-memory labels, so an out-of-range
    integer raises at the selection. The lazy path only composes the key, so
    it checks it here. Checking the key reads nothing.

    Parameters
    ----------
    k : Any
        The key along the coordinate's dimension: only an integer or a
        non-empty integer array is checked.
    size : int
        The length of the coordinate.

    Raises
    ------
    IndexError
        For an integer, or an integer in an array, that is not in
        ``[-size, size)``.
    """
    if isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)):
        values = np.asarray([k])
    elif isinstance(k, np.ndarray) and k.dtype.kind in "iu" and k.size:
        values = k
    else:
        return
    low, high = int(values.min()), int(values.max())
    if high >= size or low < -size:
        bad = high if high >= size else low
        raise IndexError(f"index {bad} is out of bounds for axis 0 with size {size}")


def _selects_nothing(k: Any) -> bool:
    """Whether the array key ``k`` selects no label.

    An empty slice needs no check: it composes to an empty range, which
    selects nothing and reads nothing.

    Parameters
    ----------
    k : Any
        The key along the coordinate's dimension.

    Returns
    -------
    bool
        True for an array of size 0, of any number of dimensions: a numpy
        array, or a dask (or other) array whose shape is known. False for
        anything else, including a dask array with an unknown (NaN) length,
        whose emptiness is known only by computing it.
    """
    if not (isinstance(k, np.ndarray) or _is_other_array(k)):
        return False
    shape = k.shape
    return all(isinstance(n, (int, np.integer)) for n in shape) and 0 in shape


def _selects_everything(indexer: Any, size: int) -> bool:
    """Whether ``indexer`` is a slice that keeps all ``size`` labels in order.

    Parameters
    ----------
    indexer : Any
        One indexer along the coordinate's dimension.
    size : int
        The length of the coordinate.

    Returns
    -------
    bool
        True for a slice that normalises to ``(0, size, 1)``.
    """
    return isinstance(indexer, slice) and indexer.indices(size) == (0, size, 1)


class _LabelsAt(indexing.ExplicitlyIndexedNDArrayMixin):
    """Labels of a coordinate at given positions, taken from its one read.

    The data of a selection that leaves the `IndexVariable`, taken before
    the read: a scalar (an integer key) or a multi-dimensional array (a
    vectorized key). Using it reads the whole coordinate (once, shared) and
    takes the labels from the read labels as a default open does, so it has
    a default open's values and dtype. Positions that select nothing need no
    read: until the coordinate is read they give an empty array of the
    predicted dtype, and after it one of the read dtype.

    Parameters
    ----------
    adapter : _LazyIndexingAdapter
        An adapter over the coordinate's label holder.
    positions : int or numpy.ndarray
        The labels' positions in the coordinate, from 0: an integer, or an
        integer array of any number of dimensions.
    """

    __slots__ = ("_adapter", "_positions")

    def __init__(self, adapter: _LazyIndexingAdapter, positions: int | np.ndarray) -> None:
        self._adapter = adapter
        self._positions = positions

    @property
    def shape(self) -> tuple[int, ...]:
        return np.shape(self._positions)

    @property
    def dtype(self) -> Any:
        # The prediction until the read; then the labels' own dtype (a
        # default open gives ``datetime64[ns]`` for a NaT scalar, whatever
        # the unit).
        if self._adapter._labels.loaded:
            return self.get_duck_array().dtype
        return self._adapter.dtype

    def get_duck_array(self) -> np.ndarray:
        adapter = self._adapter
        positions = self._positions
        if isinstance(positions, np.ndarray) and positions.size == 0 and not adapter._labels.loaded:
            return np.empty(positions.shape, dtype=adapter.dtype)
        _ = adapter.array  # the one shared read
        if isinstance(positions, np.ndarray):
            return np.asarray(adapter.vindex[indexing.VectorizedIndexer((positions,))])
        return np.asarray(adapter[indexing.BasicIndexer((positions,))])

    def _get(self, indexer: indexing.ExplicitIndexer, func_name: str) -> np.ndarray:
        return getattr(indexing.NumpyIndexingAdapter(self.get_duck_array()), func_name)(indexer)

    def __getitem__(self, indexer: indexing.ExplicitIndexer) -> np.ndarray:
        return self._get(indexer, "__getitem__")

    def _oindex_get(self, indexer: indexing.ExplicitIndexer) -> np.ndarray:
        return self._get(indexer, "_oindex_get")

    def _vindex_get(self, indexer: indexing.ExplicitIndexer) -> np.ndarray:
        return self._get(indexer, "_vindex_get")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(shape={self.shape}, dtype={self.dtype!r})"


class _LazyIndexingAdapter(indexing.PandasIndexingAdapter):
    """`PandasIndexingAdapter` whose `pandas.Index` is read on first access.

    It is the data object of a real `IndexVariable`, so immutability,
    no-chunking and copy semantics are xarray's own. It overrides only what
    would otherwise read the labels: the ``array`` attribute itself (the
    read), the metadata xarray asks for while formatting or checking
    (``dtype``, ``shape``, ``nbytes``, ``_in_memory``, the reprs), selection
    (composes positions while unread, except for the keys
    `_must_read_to_select` names) and copying and pickling (share the one
    read).

    Parameters
    ----------
    labels : _LazyLabels or pandas.Index or array-like
        The shared labels. Anything else is taken as labels already in memory,
        which is how the base `_index_get` re-wraps a selected `pandas.Index`.
    dtype : numpy.dtype, optional
        The dtype the coordinate's read is predicted to produce
        (`_read_dtype`), which it reports until the labels are read; inferred
        from in-memory labels when omitted. Once read, the coordinate and its
        selections report the dtype of the values the read gave (`dtype`).
    cftime : bool, default False
        Whether the labels are predicted to read as cftime dates
        (`_reads_cftime`), so an empty selection of them, used before the
        read, is a `CFTimeIndex`.
    """

    __slots__ = ("_cftime", "_labels")

    def __init__(self, labels: _LazyLabels | Any, dtype: Any = None, cftime: bool = False) -> None:
        # The base `__init__` would read: it casts its argument to an index.
        if not isinstance(labels, _LazyLabels):
            in_memory = indexing.PandasIndexingAdapter(labels, dtype)
            labels = _LazyLabels(in_memory.shape, index=in_memory.array)
            dtype = in_memory.dtype
        self._labels = labels
        self._dtype = dtype
        self._cftime = cftime

    @property
    def dtype(self) -> Any:  # type: ignore[override]
        # Base: the ``dtype`` given at construction. Here that is only the
        # prediction made before the read, from metadata; once the coordinate
        # is read, the dtype of the values the read gave, which is what a
        # default open (built from those values) reports, for the coordinate
        # and for every selection of it. `__array__`, `get_duck_array`,
        # `nbytes`, the selections of read labels and `_convert_scalar` all
        # take it from here.
        read_dtype = self._labels.read_dtype
        return self._dtype if read_dtype is None else read_dtype

    def __array__(self, dtype: Any = None, /, *, copy: bool | None = None) -> np.ndarray:
        # Base: takes ``self.dtype`` and then reads, which would cast the read
        # labels to the prediction (cftime dates to ``datetime64``, or
        # ``datetime64`` to integers through ``object``). Read first.
        _ = self.array
        return super().__array__(dtype, copy=copy)

    # The base class keeps the index in an ``array`` slot; this property
    # shadows it, so every base method that touches ``self.array`` triggers
    # (or reuses) the one shared read.
    @property  # type: ignore[override]
    def array(self) -> pd.Index:
        labels = self._labels
        if not labels.loaded and self.shape == (0,):
            # An empty selection of unread labels: nothing to read. Until the
            # coordinate is read, its labels follow the prediction.
            return _no_labels(self._dtype, self._cftime)
        return labels.read()

    @property
    def _known(self) -> bool:
        """Whether the labels are known without a backend read."""
        return self._labels.loaded or self.shape == (0,)

    @property
    def _in_memory(self) -> bool:
        # `Variable._in_memory` delegates here; formatting and
        # ``open_dataset(chunks=...)`` check it, and the base reads.
        return self._known and super()._in_memory

    @property
    def shape(self) -> tuple[int, ...]:
        # Base: ``(len(self.array),)``, which would read. Every size, dims
        # and repr check asks for it.
        return self._labels.shape

    @property
    def nbytes(self) -> int:
        # Base: ``len(self.array)`` again (``Dataset.nbytes``, the HTML repr).
        dtype = self.dtype
        if not self._known and isinstance(dtype, np.dtype):
            return dtype.itemsize * self.shape[0]
        return super().nbytes

    def _index_get(self, indexer: indexing.ExplicitIndexer, func_name: str) -> Any:
        # Base: indexes ``self.array``. While the coordinate is unread, a
        # selection composes positions instead (`_LazyLabels.select`), so it
        # reads nothing until its labels are used and then takes them from
        # the coordinate's one read. Keys the lazy path cannot take
        # (`_must_read_to_select`) read as the base. Labels already known
        # (read, pre-fetched, or a selection of read labels) always take the
        # base path, as a default open does.
        labels = self._labels
        if labels.loaded:
            return super()._index_get(indexer, func_name)
        size = self.shape[0]
        (k,) = indexer.tuple
        _check_in_bounds(k, size)
        if _selects_everything(k, size):
            # Share the labels, and with them the one read (xarray selects
            # the full range internally, in `rolling` for example).
            return self.copy()
        if _selects_nothing(k):
            # An array key (numpy, or dask with a known shape) that selects
            # nothing reads nothing; it is composed like an empty numpy key.
            k = np.empty(k.shape, dtype=np.intp)
        if isinstance(k, (int, np.integer)) or (isinstance(k, np.ndarray) and k.ndim != 1):
            # A scalar or a multi-dimensional selection becomes a plain
            # Variable (`_finalize_indexing_result`): keep it lazy, copy-on-
            # write, as xarray wraps every other lazy backend variable, and
            # cached once read, unless it selects nothing, so that until the
            # coordinate is read it shows the prediction and then the read.
            root, positions = labels.locate(k if isinstance(k, np.ndarray) else int(k))
            at = indexing.CopyOnWriteArray(
                _LabelsAt(type(self)(root, self._dtype, self._cftime), positions)
            )
            return at if np.size(positions) == 0 else indexing.MemoryCachedArray(at)
        if _must_read_to_select(k):
            # A dask (or other non-numpy) array: select from the shared read.
            return super()._index_get(indexer, func_name)
        return type(self)(labels.select(k), self._dtype, self._cftime)

    def transpose(self, order: Any) -> Any:
        # Base: returns ``self.array``. A 1-D transpose is the identity.
        return self if not self._known else super().transpose(order)

    def copy(self, deep: bool = True) -> _LazyIndexingAdapter:
        # Base: ``self.array.copy(deep=True)``. A pandas.Index is immutable,
        # so copies share the one read instead (`IndexVariable.copy` makes a
        # deep copy through ``copy.deepcopy``, which routes here too).
        return type(self)(self._labels, self._dtype, self._cftime)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> _LazyIndexingAdapter:
        # Without it ``copy.deepcopy`` would deep-copy the shared labels, and
        # with them the backend array, and read them a second time.
        return self.copy()

    def __reduce__(self) -> tuple[Any, ...]:
        # The default slot pickling would ``getattr`` the ``array`` slot and
        # so read. ``copy.copy`` routes here as well.
        return (type(self), (self._labels, self._dtype, self._cftime))

    def _repr_inline_(self, max_width: int) -> str:
        # Base: formats the labels. "..." is how xarray shows a lazy array.
        return super()._repr_inline_(max_width) if self._known else "..."

    def __repr__(self) -> str:
        # Base: ``repr(self.array)``.
        if self._known:
            return super().__repr__()
        return (
            f"{type(self).__name__}(array=<not loaded>, shape={self.shape}, dtype={self.dtype!r})"
        )


class _LazyIndexVariable(IndexVariable):
    """`IndexVariable` whose ``load`` reads its lazy labels.

    `IndexVariable.load` is a no-op, because an `IndexVariable`'s data is
    normally in memory already. Without this override `Dataset.load`,
    `compute` and `xr.load_dataset` would leave the coordinate backed by the
    store, and a later first read would see whatever the store then holds.
    Nothing else is overridden.
    """

    __slots__ = ()

    def load(self, **kwargs: Any) -> _LazyIndexVariable:
        _ = self._data.array  # the one shared read
        return self

    async def load_async(self, **kwargs: Any) -> _LazyIndexVariable:
        # The backend has no async read; read synchronously, as `load`.
        return self.load()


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
    variable : IndexVariable or None
        The 1-D coordinate variable, whose data is a `_LazyIndexingAdapter`.
        None only for an instance that wraps an index that is already built.
    name : Hashable
        The coordinate name, which is also its dimension name.
    """

    def __init__(self, variable: IndexVariable | None, name: Hashable) -> None:
        self._variable = variable
        self._name = name
        self._real: PandasIndex | None = None

    @property
    def loaded(self) -> bool:
        """Whether the real index has been built.

        Building it reads the coordinate unless its labels are in memory
        already: read before, or in memory when the index was attached. Such
        a coordinate reports False until an operation builds the index,
        while its variable is in memory and its repr shows the values.
        """
        return self._real is not None

    def materialize(self) -> PandasIndex:
        """Read the coordinate once and return the `PandasIndex` it stands for.

        The read is the one the coordinate variable shares, so a coordinate
        whose values were already read, or were in memory from the open, is
        not read again. Not locked: two threads racing here both build an
        equal index and one result wins. That costs a duplicate build, not a
        wrong answer, and keeps the object picklable.

        An empty selection of a coordinate that is not read yet has no label
        to read: its index is built from the predicted empty labels and not
        kept, so that once the coordinate is read it is built from the read.

        Returns
        -------
        PandasIndex
            The built index, kept for every later call.
        """
        if self._real is None:
            data = self._variable._data
            if isinstance(data, indexing.PandasIndexingAdapter):
                # Read first: `from_variables` takes the variable's dtype
                # before it reads, and the dtype is the read's once read.
                _ = data.array
            real = PandasIndex.from_variables({self._name: self._variable}, options={})
            if isinstance(data, _LazyIndexingAdapter) and not data._labels.loaded:
                return real  # the prediction, for an empty selection
            self._real = real
        return self._real

    # -- operations that do not read the coordinate (but see `isel`, `rename`) --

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
        # A new IndexVariable on each call, as `PandasIndex` does: it shares
        # the one read but owns its attrs and encoding, so a copied Dataset
        # does not alias the original's.
        var = self._variable
        source = variables.get(self._name, var) if variables else var
        return {
            self._name: _LazyIndexVariable(
                var.dims,
                var._data.copy(),
                attrs=source.attrs,
                encoding=source.encoding,
                fastpath=True,
            )
        }

    def isel(self, indexers: Mapping[Any, int | slice | np.ndarray | Variable]) -> Index | None:
        """Select positionally.

        While unloaded it reads nothing, except for a key that cannot be
        composed lazily: a dask (or other non-numpy) array indexer along this
        dimension. Such a key reads the shared labels, unless they are in
        memory already, and builds the index from them, as the coordinate
        variable does for the same key, unless it selects nothing
        (`_selects_nothing`). A slice of any step and an integer array stay
        lazy: the new index stands for a selection of this coordinate's
        labels, which takes them from the coordinate's one read when they
        are first used. A re-dimensioning key (multi-dimensional, or along
        another dimension) and a scalar drop the index, which reads nothing
        for them.
        """
        if self._real is not None:
            return _wrap(self._real.isel(indexers))
        indexer = indexers[self._name]
        if isinstance(indexer, Variable):
            if indexer.dims != (self._name,):
                # A re-dimensioned selection cannot keep this index, as in
                # `PandasIndex.isel`.
                return None
            indexer = indexer.data
        if not isinstance(indexer, slice) and np.ndim(indexer) != 1:
            # A scalar selection drops the dimension and with it the index,
            # and a multi-dimensional one re-dimensions it.
            return None
        size = self._variable.shape[0]
        if _selects_everything(indexer, size):
            # As `PandasIndex.isel` does for ``slice(None)``: keep this index,
            # so the selection shares its one read.
            return self
        if _must_read_to_select(indexer) and not _selects_nothing(indexer):
            # The coordinate variable reads for this key too; build the index
            # from that one shared read.
            return _wrap(self.materialize().isel(indexers))
        # A new index over the selected variable, whose labels stay unread
        # until they are taken from the coordinate's one read.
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


def _lazy_index_variable(var: Variable) -> _LazyIndexVariable:
    """The lazily indexed `IndexVariable` that stands for the coordinate ``var``.

    Parameters
    ----------
    var : Variable
        A 1-D dimension coordinate fresh from the backend.

    Returns
    -------
    _LazyIndexVariable
        A variable over a `_LazyIndexingAdapter` of ``var``'s unread labels.
    """
    adapter = _LazyIndexingAdapter(_LazyLabels.of(var), _read_dtype(var), _reads_cftime(var))
    return _LazyIndexVariable(
        var.dims, adapter, attrs=var.attrs, encoding=var.encoding, fastpath=True
    )


def attach_lazy_indexes(ds: Dataset) -> Dataset:
    """Give every un-indexed 1-D dimension coordinate of ``ds`` a `LazyIndex`.

    These are exactly the coordinates xarray's default-index pass would index
    (``coord.dims == (name,)`` and not yet in ``ds.xindexes``), so with them
    already indexed that pass reads nothing.

    Parameters
    ----------
    ds : Dataset
        A Dataset fresh from the backend, its dimension coordinates still
        lazy (a lazy open pre-fetches none of them), or in memory.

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
    # Each coordinate becomes a real IndexVariable over a lazy
    # `PandasIndexingAdapter`, so xarray itself keeps it immutable and
    # unchunked. xarray's backend post-processing adds its in-memory cache
    # only to un-indexed variables; `_LazyLabels` is that cache here, shared
    # by the Dataset and the index. A coordinate already in memory is taken
    # as read by `_LazyLabels`, so no lazy selection path is ever taken for
    # it. The adapter gets the dtype the read produces (`_read_dtype`), so
    # the coordinate reports, before its read, the dtype of `engine="zarr"`
    # and of a default open, and is
    # told whether the read is predicted to give cftime dates
    # (`_reads_cftime`), so an empty selection taken before the read is a
    # `CFTimeIndex`, as after it. Both are predictions from metadata; once
    # the coordinate is read the read decides (`_LazyIndexingAdapter.dtype`),
    # for it and for every selection of it, which takes its labels from that
    # read (`_LazyLabels.select`).
    return ds.assign_coords(lazy_indexed_coordinates(variables))


def lazy_indexed_coordinates(coord_vars: Mapping[Hashable, Variable]) -> Coordinates:
    """``coord_vars`` as coordinates, with a `LazyIndex` on each 1-D dimension coordinate.

    The coordinate variables and indexes `attach_lazy_indexes` gives a
    Dataset, built before the Dataset exists. A backend passes them to the
    `Dataset` constructor and so skips the `Dataset.assign_coords` (a copy and
    a merge of the whole Dataset) that `attach_lazy_indexes` costs afterwards.

    Parameters
    ----------
    coord_vars : mapping of Hashable to Variable
        The coordinate variables of one group, fresh from the backend, in the
        order the Dataset keeps them.

    Returns
    -------
    Coordinates
        The coordinates in the same order: each ``name`` whose variable has
        ``dims == (name,)`` as a lazily indexed `IndexVariable` with a
        `LazyIndex` (see `attach_lazy_indexes`), every other one unchanged and
        unindexed.
    """
    variables: dict[Hashable, Variable] = {}
    indexes: dict[Hashable, Index] = {}
    for name, var in coord_vars.items():
        if var.dims == (name,):
            variables[name] = _lazy_index_variable(var)
            indexes[name] = LazyIndex(variables[name], name)
        else:
            variables[name] = var
    return Coordinates(coords=variables, indexes=indexes)


def unindexed_coordinate(var: Variable) -> Variable:
    """The variable the lazily indexed coordinate ``var`` stands for, without its index.

    What a default open holds for the coordinate before xarray indexes it:
    the unread backend variable `lazy_indexed_coordinates` wrapped, so each
    selection or dask chunk of it reads only its own range. Once the
    coordinate is read, or for labels in memory from the start, ``var`` as a
    plain `Variable` over those labels.

    Parameters
    ----------
    var : Variable
        A coordinate variable of a Dataset, lazily indexed or not.

    Returns
    -------
    Variable
        The un-indexed coordinate variable.
    """
    data = var._data
    if isinstance(data, _LazyIndexingAdapter) and isinstance(data._labels, _LazyLabels):
        unread = data._labels.unread_variable
        if unread is not None:
            return unread
    return var.to_base_variable()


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
