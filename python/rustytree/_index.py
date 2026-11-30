"""A lazy xarray index that reads its coordinate on first use.

By default `xr.open_datatree(engine="rustytree")` pre-fetches every 1-D
dimension coordinate and xarray builds a `PandasIndex` for each, which on a
store with hundreds of groups is most of the open time, although a session
usually selects on one or two coordinates.

With ``lazy_indexes=True`` the backend attaches a `LazyIndex` to each
dimension coordinate instead. The first operation that needs real labels
(`.sel`, alignment, concat, `ds.indexes`, ``.values``) reads the coordinate
once and builds the `PandasIndex` it stands for, which serves every later
call. Positional selection (`.isel`, a slice of any step included), `copy`,
`chunk`, pickling and `repr` never read, except two kinds of positional key
the lazy path cannot take, which read the coordinate (the shared read) and
select in memory, as a default open does: a multi-dimensional (vectorized)
key and a dask (or other non-numpy) array indexer. A key that selects
nothing reads nothing, whatever its kind: an empty slice, or an array of
size 0 of any number of dimensions, including a dask array whose shape is
known; only a dask array of unknown (NaN) length is read for, since its
emptiness is known only by computing it. A coordinate whose values are in
memory at open (a vlen string coordinate small enough for the walk's
pre-fetch, which runs on either setting) is never read again: its
`LazyIndex` builds from those values.

A coordinate inherited through a DataTree shares one `LazyIndex`, so a
parent's coordinate is read once for all its children. On a tree open, only a
coordinate stored once, at the level the children inherit from, stays unread
at open: a child group that stores its own copy of an ancestor's dimension
coordinate has both copies read at open, because DataTree's parent/child
alignment check compares two different `LazyIndex` objects by value. A
literal ``group=`` subtree open merges the ancestors' Datasets before the
indexes are attached, as a default open merges them, and reads neither.

Mechanism
---------
The coordinate is a real `xarray.IndexVariable`, as on a default open, and the
laziness lives inside its data object. That data object is a
`PandasIndexingAdapter` subclass (`_LazyIndexingAdapter`) whose
``pandas.Index`` is read from the store on first access (or taken as it is
when the values are already in memory), through a
`_LazyLabels` holder shared by the Dataset's coordinate, its copies, the
`LazyIndex` and every DataTree node that inherits the coordinate, so all of
them see one read. A slice taken after the read slices the read labels; one
taken before it keeps its own holder, reads nothing until its labels are
used and then makes one backend read, of the range that covers them (only
those labels for a step of 1; from the first selected position to the last,
gaps included, for any other step, since the backend applies the step in
memory), unless it keeps every label, in which case it shares the parent's
holder. A CF time in a standard calendar is the exception: whether its dates
decode to ``datetime64`` or to cftime dates depends on all of them, so its
selections take their labels from the whole coordinate's shared read
(`_SharedLabelsArray`).

The dtype the coordinate reports before its read is a prediction from
metadata (`_read_dtype`); once read, it is the dtype of the values the read
gave, which is what a default open, built from those values, reports. The
two differ only for a standard-calendar CF time whose reference date and
stored dates decode to different kinds (``docs/usage.md``, *Lazy indexes*).

Because the coordinate is an `IndexVariable`, xarray's own rules apply to
it: its values cannot be written (``ds["x"][0] = v`` raises `TypeError`,
``ds["x"].values = v`` raises `ValueError`, the array ``.values`` returns is
read-only), it is never turned into a dask array (`Dataset.chunk`,
``open_dataset(chunks=...)``), and copies share the immutable index. New
labels go in with `assign_coords`.

A few xarray operations need the labels themselves and so read the
coordinate (once, like every other read): `Dataset.equals` and
`Variable.equals` compare the indexes, `dask.base.tokenize` hashes them, and
`load`, `compute` and `xr.load_dataset` read them so the result no longer
depends on the store.

The design relies on two xarray internals, `PandasIndexingAdapter` (the data
object of every `IndexVariable`) and `IndexVariable` itself; it is tested with
xarray 2026.9.0.

Limitation
----------
xarray aligns indexes by their exact type, and every operation here returns a
`LazyIndex` so that objects from one lazy open stay compatible; in exchange,
a join with a `PandasIndex`-indexed object, `reindex` to new labels and a
concat that starts from a `PandasIndex`-indexed object fail, and
`Dataset.identical` is False against a default open. :func:`to_pandas_indexes`
converts back. ``docs/usage.md`` (section *Lazy indexes*) is the full
statement.
"""

from __future__ import annotations

import functools
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from xarray import CFTimeIndex, Coordinates, Dataset, IndexVariable, Variable
from xarray.coding.common import _ElementwiseFunctionArray
from xarray.coding.times import _is_standard_calendar, decode_cf_datetime
from xarray.core import indexing
from xarray.core.indexes import safe_cast_to_index
from xarray.core.utils import is_duck_array
from xarray.indexes import Index, PandasIndex

from rustytree._array import RustyBackendArray, cast_to_read_dtype

__all__ = ["LazyIndex", "attach_lazy_indexes", "to_pandas_indexes"]


def _read_dtype(var: Variable) -> np.dtype:
    """The dtype a read of ``var`` produces, found without reading it.

    That is ``var.dtype`` for every coordinate except an unread vlen string
    one: `RustyBackendArray` declares ``object`` for it but reads
    `numpy.dtypes.StringDType`, the dtype ``engine="zarr"`` and a default
    open without ``chunks`` report for it. The backend array is
    reached through the `LazilyIndexedArray` layers around it, which never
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


def _cf_datetime_decoder(var: Variable) -> _ElementwiseFunctionArray | None:
    """The CF time decoding wrapper of ``var``, or None.

    xarray's CF time decoding wraps the backend array in an
    `_ElementwiseFunctionArray` over a `functools.partial` of
    `decode_cf_datetime` that carries the units, calendar, ``use_cftime`` and
    ``time_unit``, and declares the dtype decided at open. Nothing is read.

    Parameters
    ----------
    var : Variable
        A coordinate variable fresh from the backend.

    Returns
    -------
    _ElementwiseFunctionArray or None
        The wrapper; None for ``decode_times=False`` and for any coordinate
        that is not a CF time.
    """
    array = var._data
    while isinstance(array, _ElementwiseFunctionArray):
        func = array.func
        if isinstance(func, functools.partial) and func.func is decode_cf_datetime:
            return array
        array = array.array
    return None


def _reads_cftime(var: Variable) -> bool:
    """Whether a read of ``var`` is predicted to give cftime dates.

    xarray's CF time decoding decides at open whether the dates decode to
    ``datetime64`` or to cftime objects (a non-standard calendar,
    ``use_cftime=True``, or a date ``datetime64`` cannot hold) and declares
    the dtype it decided on its wrapper (`_cf_datetime_decoder`).
    `decode_cf_datetime` gives ``datetime64`` or cftime objects, so a
    declared ``object`` dtype there means cftime. Nothing is read and
    nothing is imported from cftime.

    On this backend the decision is made from the reference date of the
    units alone (`rustytree.backend._metadata_only_datetime_dtype`), not
    from the stored values, so for a standard calendar it is only a
    prediction (`_kind_depends_on_values`): the read decides, and every
    selection follows the read once it is made.

    Parameters
    ----------
    var : Variable
        A coordinate variable fresh from the backend.

    Returns
    -------
    bool
        True when the declared dtype of ``var``'s CF time decoding is
        ``object``; False otherwise, including ``decode_times=False`` and any
        coordinate that is not a CF time.
    """
    decoder = _cf_datetime_decoder(var)
    return decoder is not None and decoder.dtype == np.dtype(object)


def _kind_depends_on_values(var: Variable) -> bool:
    """Whether the decoded kind of ``var``'s labels depends on every value.

    A CF time in a standard calendar (``standard``, ``gregorian``,
    ``proleptic_gregorian``, or no calendar), decoded without
    ``use_cftime=True``, decodes to ``datetime64`` when every stored date
    fits the ``time_unit`` range, and otherwise to cftime dates (or, without
    cftime or with ``use_cftime=False``, raises). That is decided over the
    whole array a decode is given, so a part of the coordinate can decode to
    another kind than the whole: for ``days since 2000-01-01`` and the values
    ``[0, 1, 400000]``, the first two decode to ``datetime64`` alone and to
    cftime dates with the third. A default open decodes the whole
    coordinate. Nothing is read.

    Parameters
    ----------
    var : Variable
        A coordinate variable fresh from the backend.

    Returns
    -------
    bool
        True for such a CF time; False for every other coordinate,
        including a non-standard calendar, ``use_cftime=True`` (always
        cftime) and ``decode_times=False``.
    """
    decoder = _cf_datetime_decoder(var)
    if decoder is None:
        return False
    keywords = decoder.func.keywords
    calendar = keywords.get("calendar") or "standard"
    return keywords.get("use_cftime") is not True and _is_standard_calendar(calendar)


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
    return safe_cast_to_index(np.empty(1, dtype=dtype))[:0]


def _is_in_memory(array: Any) -> bool:
    """Whether ``array`` holds its values in memory rather than in a store.

    Parameters
    ----------
    array : Any
        A coordinate's data object, or None.

    Returns
    -------
    bool
        True for an array that is not explicitly indexed (a numpy or other
        duck array) and for a `NumpyIndexingAdapter`; False for None and for
        a lazily indexed backend array.
    """
    if array is None:
        return False
    return not isinstance(array, indexing.ExplicitlyIndexed) or isinstance(
        array, indexing.NumpyIndexingAdapter
    )


class _LazyLabels:
    """The one, shared read of a 1-D coordinate into a `pandas.Index`.

    Every `_LazyIndexingAdapter` that stands for the same labels holds the
    same instance, so the coordinate, its copies, the `LazyIndex` and every
    DataTree node that inherits it see one read. There is no lock: two
    threads racing in `read` both build an equal index and one wins, which
    costs a duplicate read, not a wrong answer, and keeps the object
    picklable.

    Parameters
    ----------
    array : Any
        The unread backend array (explicitly indexed), or None when ``index``
        is given. An array that is already in memory (a numpy array, or a
        `NumpyIndexingAdapter` over one) is taken as read: it becomes the
        labels at once, so `read` never treats it as a backend array. So is
        an array of shape ``(0,)``, which has no labels to read.
    shape : tuple of int
        The shape of the labels, known from metadata.
    index : pandas.Index, optional
        Labels that are already in memory.

    Attributes
    ----------
    read_dtype : numpy.dtype or None
        The dtype of the values the read of the backend array gave, which is
        the dtype a default open, built from those values, reports; None
        until that read, and for labels in memory from the start.
    """

    __slots__ = ("_array", "_index", "read_dtype", "shape")

    def __init__(self, array: Any, shape: tuple[int, ...], index: pd.Index | None = None) -> None:
        if index is None and _is_in_memory(array):
            index = safe_cast_to_index(np.asarray(array))
            array = None
        elif index is None and shape == (0,):
            # No labels, so nothing to read: the backend is never called.
            index = safe_cast_to_index(np.empty(0, dtype=array.dtype))
            array = None
        self._array = array
        self._index = index
        self.read_dtype: np.dtype | None = None
        self.shape = shape

    @property
    def loaded(self) -> bool:
        """Whether the labels are in memory: read, or in memory from the start."""
        return self._index is not None

    @property
    def unread_array(self) -> Any:
        """The backend array while the labels are unread, else None."""
        return self._array if self._index is None else None

    def read(self) -> pd.Index:
        """Read the backend array once and return the labels.

        Returns
        -------
        pandas.Index
            The labels, kept for every later call.
        """
        index = self._index
        if index is None:
            array = self._array
            if array is None:  # another thread finished the read meanwhile
                return self._index
            values = np.asarray(array.get_duck_array())
            index = safe_cast_to_index(values)
            # Set before the index, so `loaded` implies a known read dtype.
            self.read_dtype = values.dtype
            self._index = index
            # Drop the store handle: pickles and copies carry the labels from
            # now on, and the labels no longer depend on the store.
            self._array = None
        return index


def _must_read_to_select(key: tuple[Any, ...]) -> bool:
    """Whether selecting ``key`` from unread labels has to read them first.

    Two kinds of key cannot stay lazy. A multi-dimensional (vectorized) key
    leaves the `IndexVariable`. A dask (or other non-numpy) array cannot
    index the backend array; a default open indexes its in-memory labels with
    it, which computes it. Such a key reads the whole coordinate (the shared
    read) and indexes it in memory, as a default open does. Every slice stays
    lazy, whatever its step: the backend reads a stepped slice (#111). Callers
    check `_selects_nothing` first, so a key of these kinds that selects
    nothing (`_selects_nothing` says which) reads nothing.

    Parameters
    ----------
    key : tuple
        The entries of an explicit indexer, one per dimension, or the one
        indexer `LazyIndex.isel` is given.

    Returns
    -------
    bool
        True when the selection must read the labels.
    """
    for k in key:
        if isinstance(k, np.ndarray):
            if k.ndim > 1:
                return True
        elif is_duck_array(k) and not isinstance(k, np.generic):
            return True
    return False


def _check_in_bounds(key: tuple[Any, ...], size: int) -> None:
    """Raise `IndexError` for an integer in ``key`` outside ``size`` labels.

    A default open selects from its in-memory labels, so an out-of-range
    integer raises at the selection. The lazy path only composes the key, and
    a lazily indexed backend array would raise later, when the labels are
    used, or wrap a negative integer around. Checking the key reads nothing.

    Parameters
    ----------
    key : tuple
        The entries of an explicit indexer, one per dimension.
    size : int
        The length of the coordinate.

    Raises
    ------
    IndexError
        For an integer, or an integer array entry, that is not in
        ``[-size, size)``.
    """
    for k in key:
        if isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)):
            values = np.asarray([k])
        elif isinstance(k, np.ndarray) and k.dtype.kind in "iu" and k.size:
            values = k
        else:
            continue
        low, high = int(values.min()), int(values.max())
        if high >= size or low < -size:
            bad = high if high >= size else low
            raise IndexError(f"index {bad} is out of bounds for axis 0 with size {size}")


def _selects_nothing(key: tuple[Any, ...], size: int) -> bool:
    """Whether ``key`` selects no label of a 1-D coordinate of ``size`` labels.

    Parameters
    ----------
    key : tuple
        The entries of an explicit indexer, or the one indexer `LazyIndex.isel`
        is given.
    size : int
        The length of the coordinate.

    Returns
    -------
    bool
        True for one slice (of any step) that selects nothing, and for one
        array of size 0, of any number of dimensions: a numpy array, or a
        dask (or other duck) array whose shape is known. False for anything
        else, including a dask array with an unknown (NaN) length, whose
        emptiness is known only by computing it.
    """
    if len(key) != 1:
        return False
    (k,) = key
    if isinstance(k, slice):
        return len(range(*k.indices(size))) == 0
    if isinstance(k, np.generic) or not is_duck_array(k):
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


class _SharedLabelsArray(indexing.ExplicitlyIndexedNDArrayMixin):
    """A coordinate's full labels, from its one shared read, as a lazy array.

    The source of the positional selections of a coordinate whose decoded
    kind depends on every value (`_kind_depends_on_values`): a selection
    taken before the read wraps it in a `LazilyIndexedArray`, which composes
    keys without reading, and when its labels are used it reads the whole
    coordinate (the shared read, once) and selects from those labels as a
    default open does, so it has the values, dtype and index type of a
    default open's selection. Reading only the selected range would decode
    those dates alone, which can give another kind than the whole.

    Parameters
    ----------
    adapter : _LazyIndexingAdapter
        An adapter over the coordinate's shared `_LazyLabels`.
    """

    __slots__ = ("_adapter",)

    def __init__(self, adapter: _LazyIndexingAdapter) -> None:
        self._adapter = adapter

    @property
    def shape(self) -> tuple[int, ...]:
        return self._adapter.shape

    @property
    def dtype(self) -> Any:
        # The prediction until the shared read, then the read's dtype.
        return self._adapter.dtype

    def get_duck_array(self) -> np.ndarray:
        return np.asarray(self._adapter)

    def _select(self, indexer: indexing.ExplicitIndexer, func_name: str) -> np.ndarray:
        # The base class's selection on the read labels, as a default open's.
        selected = indexing.PandasIndexingAdapter._index_get(self._adapter, indexer, func_name)
        return np.asarray(selected)

    def __getitem__(self, indexer: indexing.ExplicitIndexer) -> np.ndarray:
        return self._select(indexer, "__getitem__")

    def _oindex_get(self, indexer: indexing.OuterIndexer) -> np.ndarray:
        return self._select(indexer, "_oindex_get")

    def _vindex_get(self, indexer: indexing.VectorizedIndexer) -> np.ndarray:
        return self._select(indexer, "_vindex_get")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(shape={self.shape}, dtype={self.dtype!r})"


class _LazyIndexingAdapter(indexing.PandasIndexingAdapter):
    """`PandasIndexingAdapter` whose `pandas.Index` is read on first access.

    It is the data object of a real `IndexVariable`, so immutability,
    no-chunking and copy semantics are xarray's own. It overrides only what
    would otherwise read the labels: the ``array`` attribute itself (the
    read), the metadata xarray asks for while formatting or checking
    (``shape``, ``nbytes``, ``_in_memory``, the reprs), selection (stays lazy
    while unread, except for the keys `_must_read_to_select` names) and
    copying and pickling (share the one read).

    Parameters
    ----------
    labels : _LazyLabels or pandas.Index or array-like
        The shared labels. Anything else is taken as labels already in memory,
        which is how the base `_index_get` re-wraps a selected `pandas.Index`
        and how an empty selection gets its labels.
    dtype : numpy.dtype, optional
        The dtype the coordinate's read is predicted to produce
        (`_read_dtype`), which it reports until the labels are read; inferred
        from in-memory labels when omitted. Once read, the coordinate reports
        the dtype of the values the read gave (`dtype`).
    cftime : bool, default False
        Whether the labels are predicted to read as cftime dates
        (`_reads_cftime`), so an empty selection of them, taken before the
        read, is a `CFTimeIndex`.
    shared : _LazyLabels, optional
        The coordinate's full shared labels, for a coordinate whose decoded
        kind depends on every value (`_kind_depends_on_values`): its
        positional selections take their labels from that one read
        (`_SharedLabelsArray`), and report its dtype once it is made. None
        for every other coordinate.
    """

    __slots__ = ("_cftime", "_labels", "_shared")

    def __init__(
        self,
        labels: _LazyLabels | Any,
        dtype: Any = None,
        cftime: bool = False,
        shared: _LazyLabels | None = None,
    ) -> None:
        # The base `__init__` would read: it casts its argument to an index.
        if not isinstance(labels, _LazyLabels):
            in_memory = indexing.PandasIndexingAdapter(labels, dtype)
            labels = _LazyLabels(None, in_memory.shape, in_memory.array)
            dtype = in_memory.dtype
        self._labels = labels
        self._dtype = dtype
        self._cftime = cftime
        self._shared = shared

    @property
    def dtype(self) -> Any:  # type: ignore[override]
        # Base: the ``dtype`` given at construction. Here that is only the
        # prediction made before the read, from metadata; once the labels are
        # read, the dtype of the values the read gave, which is what a default
        # open (built from those values) reports. `__array__`, `get_duck_array`,
        # `nbytes`, the selections of read labels and `_convert_scalar` all
        # take it from here. A selection of a coordinate whose kind depends on
        # its values follows the full coordinate's read as soon as it is made,
        # since its own labels come from it.
        labels = self._labels
        if labels.read_dtype is not None and labels.loaded:
            return labels.read_dtype
        shared = self._shared
        if shared is not None and shared.read_dtype is not None and shared.loaded:
            return shared.read_dtype
        return self._dtype

    def __array__(self, dtype: Any = None, /, *, copy: bool | None = None) -> np.ndarray:
        # Base: takes ``self.dtype`` and then reads, which would cast the read
        # labels to the prediction (cftime dates to ``datetime64``, or
        # ``datetime64`` to integers through ``object``). Read first.
        _ = self.array
        return super().__array__(dtype, copy=copy)

    def _empty_is_cftime(self) -> bool:
        """Whether an empty selection of the unread labels is a `CFTimeIndex`:
        the prediction, or, once the shared labels it follows are read, what
        they are."""
        shared = self._shared
        if shared is not None and shared.loaded:
            return isinstance(shared.read(), CFTimeIndex)
        return self._cftime

    # The base class keeps the index in an ``array`` slot; this property
    # shadows it, so every base method that touches ``self.array`` triggers
    # (or reuses) the one shared read.
    @property  # type: ignore[override]
    def array(self) -> pd.Index:
        return self._labels.read()

    @property
    def _in_memory(self) -> bool:
        # `Variable._in_memory` delegates here; formatting and
        # ``open_dataset(chunks=...)`` check it, and the base reads.
        return self._labels.loaded and super()._in_memory

    @property
    def shape(self) -> tuple[int, ...]:
        # Base: ``(len(self.array),)``, which would read. Every size, dims
        # and repr check asks for it.
        return self._labels.shape

    @property
    def nbytes(self) -> int:
        # Base: ``len(self.array)`` again (``Dataset.nbytes``, the HTML repr).
        dtype = self.dtype
        if not self._labels.loaded and isinstance(dtype, np.dtype):
            return dtype.itemsize * self.shape[0]
        return super().nbytes

    def _index_get(self, indexer: indexing.ExplicitIndexer, func_name: str) -> Any:
        # Base: indexes ``self.array``. While unread, index the backend array
        # lazily instead (`LazyIndex.isel`, `Dataset.isel`), so a slice makes
        # one backend read, of the range covering its labels, when it needs
        # them. A key that selects nothing (`_selects_nothing`) reads nothing,
        # with empty labels of the index type a read gives (`_no_labels`);
        # any other key the lazy path cannot take (`_must_read_to_select`)
        # reads as the base. Labels already in memory (read, pre-fetched or
        # empty) always take the base path.
        array = self._labels.unread_array
        if array is None:
            return super()._index_get(indexer, func_name)
        _check_in_bounds(indexer.tuple, self.shape[0])
        if _selects_nothing(indexer.tuple, self.shape[0]):
            # No labels to read: select from empty labels of the same dtype,
            # which gives the shape (and, for a multi-dimensional key, the
            # plain array) the base gives. Never hand an empty selection to the
            # backend: xarray cannot read an empty negative-step slice, which is
            # also what an empty slice of a lazy reversal composes to.
            dtype = self.dtype
            empty = _no_labels(dtype, self._empty_is_cftime())
            return type(self)(empty, dtype)._index_get(indexer, func_name)
        if _must_read_to_select(indexer.tuple):
            return super()._index_get(indexer, func_name)
        if len(indexer.tuple) == 1 and _selects_everything(indexer.tuple[0], self.shape[0]):
            # Share the labels, and with them the one read (xarray selects
            # the full range internally, in `rolling` for example).
            return self.copy()
        if self._labels is self._shared:
            # The decoded kind depends on every value (`_kind_depends_on_values`):
            # select from the full coordinate's shared read, not the backend.
            array = indexing.LazilyIndexedArray(_SharedLabelsArray(self.copy()))
        # The base pairs `_oindex_get`, `_vindex_get` and `__getitem__` with
        # outer, vectorized and basic indexers, which is how `apply_indexer`
        # dispatches; ``func_name`` serves only the base path above.
        selected = indexing.apply_indexer(array, indexer)
        if len(selected.shape) == 1:
            return type(self)(
                _LazyLabels(selected, selected.shape), self._dtype, self._cftime, self._shared
            )
        # A scalar becomes a plain Variable (`_finalize_indexing_result`):
        # keep it lazy, read at most once and copy-on-write, as xarray wraps
        # every other lazy backend variable. Where the read dtype differs from
        # the declared one (a vlen string), declare the read dtype, as a
        # default open's in-memory scalar has it. A selection of the shared
        # labels already declares the prediction until their read, then the
        # read's dtype (`_SharedLabelsArray.dtype`).
        if self._shared is None and selected.dtype != self._dtype:
            selected = _ElementwiseFunctionArray(
                selected, functools.partial(cast_to_read_dtype, read_dtype=self._dtype), self._dtype
            )
        return indexing.MemoryCachedArray(indexing.CopyOnWriteArray(selected))

    def transpose(self, order: Any) -> Any:
        # Base: returns ``self.array``. A 1-D transpose is the identity.
        return self if not self._labels.loaded else super().transpose(order)

    def copy(self, deep: bool = True) -> _LazyIndexingAdapter:
        # Base: ``self.array.copy(deep=True)``. A pandas.Index is immutable,
        # so copies share the one read instead (`IndexVariable.copy` makes a
        # deep copy through ``copy.deepcopy``, which routes here too).
        return type(self)(self._labels, self._dtype, self._cftime, self._shared)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> _LazyIndexingAdapter:
        # Without it ``copy.deepcopy`` would deep-copy the shared labels, and
        # with them the backend array, and read them a second time.
        return self.copy()

    def __reduce__(self) -> tuple[Any, ...]:
        # The default slot pickling would ``getattr`` the ``array`` slot and
        # so read. ``copy.copy`` routes here as well.
        return (type(self), (self._labels, self._dtype, self._cftime, self._shared))

    def _repr_inline_(self, max_width: int) -> str:
        # Base: formats the labels. "..." is how xarray shows a lazy array.
        return super()._repr_inline_(max_width) if self._labels.loaded else "..."

    def __repr__(self) -> str:
        # Base: ``repr(self.array)``.
        if self._labels.loaded:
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
        already: read before, or in memory from the open, as a vlen string
        coordinate the walk pre-fetched is. Such a coordinate reports False
        until an operation builds the index, while its variable is in memory
        and its repr shows the values.
        """
        return self._real is not None

    def materialize(self) -> PandasIndex:
        """Read the coordinate once and return the `PandasIndex` it stands for.

        The read is the one the coordinate variable shares, so a coordinate
        whose values were already read, or were in memory from the open, is
        not read again. Not locked: two threads racing here both build an
        equal index and one result wins. That costs a duplicate build, not a
        wrong answer, and keeps the object picklable.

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
            self._real = PandasIndex.from_variables({self._name: self._variable}, options={})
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

        While unloaded it reads nothing, except for a key the backend cannot
        select lazily: a dask (or other non-numpy) array indexer along this
        dimension. Such a key reads the shared labels, unless they are in
        memory already, and builds the index from them, as the coordinate
        variable does for the same key, unless it selects nothing
        (`_selects_nothing`). A slice of any step stays lazy. A
        re-dimensioning key (multi-dimensional, or along another dimension)
        and a scalar drop the index, which reads nothing for them (the
        coordinate variable still reads for a multi-dimensional key).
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
        if not isinstance(indexer, slice) and np.ndim(indexer) == 0:
            # A scalar selection drops the dimension and with it the index.
            return None
        size = self._variable.shape[0]
        if _selects_everything(indexer, size):
            # As `PandasIndex.isel` does for ``slice(None)``: keep this index,
            # so the selection shares its one read.
            return self
        if _must_read_to_select((indexer,)) and not _selects_nothing((indexer,), size):
            # The coordinate variable reads for this key too; build the index
            # from that one shared read.
            return _wrap(self.materialize().isel(indexers))
        # A new index over the selected variable, whose labels stay unread (or
        # are empty and in memory, for a key that keeps no label).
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
    labels = _LazyLabels(indexing.as_indexable(var._data), var.shape)
    shared = labels if _kind_depends_on_values(var) else None
    adapter = _LazyIndexingAdapter(labels, _read_dtype(var), _reads_cftime(var), shared)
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
        lazy, or in memory where the walk pre-fetched them (vlen strings
        within its size limit).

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
    # by the Dataset and the index. A coordinate the walk pre-fetched anyway
    # (a vlen string one within its size limit) is already in memory:
    # `_LazyLabels` takes it as read, so no lazy selection path is ever taken
    # for it. The adapter gets the dtype the read produces, not the declared
    # one (`_read_dtype`), so the coordinate reports, before its read, the
    # dtype of `engine="zarr"` and of a default open without chunks, and is
    # told whether the read is predicted to give cftime dates
    # (`_reads_cftime`), so an empty selection taken before the read is a
    # `CFTimeIndex`, as after it. Both are predictions from metadata; once
    # the labels are read the read decides (`_LazyIndexingAdapter.dtype`), and
    # a CF time whose decoded kind depends on its values selects from the
    # full read (`_kind_depends_on_values`).
    lazy = {name: _lazy_index_variable(var) for name, var in variables.items()}
    indexes = {name: LazyIndex(var, name) for name, var in lazy.items()}
    return ds.assign_coords(Coordinates(coords=lazy, indexes=indexes))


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
