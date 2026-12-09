"""Minimal pandas for the pyw wasm interpreter.

A small, pure-Python subset written on top of pyw's numpy: ``read_csv``, ``Series`` and
``DataFrame`` with column access, ``apply``/``map``, element-wise arithmetic and
comparisons, boolean filtering, reductions and ``to_numpy``.

Differences from pandas worth knowing:
  * the index is a plain list of labels (a RangeIndex unless filtered); there is no
    MultiIndex, no ``groupby``, no dates;
  * dtypes are int64, float64, bool and object (strings), inferred per column;
  * ``to_numpy`` works on numeric and bool columns only (pyw's numpy has no strings).
"""

import builtins as _bi
import csv as _csv
import io as _io
import math as _math
import numbers as _numbers
import operator as _op

import numpy as _np

__version__ = "0.1.0+pyw"

nan = float("nan")
NA_VALUES = {"", "NA", "N/A", "NaN", "nan", "NULL", "null", "None", "#N/A", "-nan", "-NaN"}


def isna(v):
    """True for a missing value (None or NaN); element-wise on a Series or DataFrame."""
    if isinstance(v, (Series, DataFrame)):
        return v.isna()
    return v is None or (isinstance(v, float) and _math.isnan(v))


def notna(v):
    if isinstance(v, (Series, DataFrame)):
        return v.notna()
    return not isna(v)


isnull, notnull = isna, notna


def _infer_dtype(values):
    kinds = set()
    for v in values:
        if isna(v):
            kinds.add("na")
        elif isinstance(v, _bi.bool):
            kinds.add("bool")
        elif isinstance(v, _numbers.Integral):
            kinds.add("int")
        elif isinstance(v, _numbers.Real):
            kinds.add("float")
        else:
            kinds.add("object")
    if kinds <= {"int"} and kinds:
        return "int64"
    if kinds <= {"int", "float", "na"}:  # numbers with gaps are floats, as in pandas
        return "float64"
    if kinds == {"bool"}:
        return "bool"
    return "object"


def _cast(values, dtype):
    if dtype == "float64":
        return [nan if isna(v) else float(v) for v in values]
    if dtype == "int64":
        return [int(v) for v in values]
    return list(values)


def _fmt_column(values, dtype):
    """Strings for the values of one column, formatted like pandas."""
    if dtype == "float64":
        finite = [v for v in values if not _math.isnan(v) and not _math.isinf(v)]
        decimals = 1
        for v in finite:
            s = f"{v:.6f}".rstrip("0")
            decimals = _bi.max(decimals, len(s.split(".")[1]))
        big = finite and _bi.max(abs(v) for v in finite) >= 1e16
        return [("NaN" if _math.isnan(v) else ("inf" if v > 0 else "-inf") if _math.isinf(v)
                 else f"{v:.6e}" if big else f"{v:.{decimals}f}") for v in values]
    return ["NaN" if isna(v) else str(v) for v in values]


def _elided(n, limit=60, keep=5):
    """Row positions to display, with None marking the '...' gap."""
    if n <= limit:
        return list(range(n))
    return list(range(keep)) + [None] + list(range(n - keep, n))


# ---- Series ------------------------------------------------------------------------------------

class Series:
    """One labelled column of values."""

    def __init__(self, data=None, index=None, name=None, dtype=None):
        if isinstance(data, Series):
            values, index, name = list(data._v), index or list(data.index), name if name is not None else data.name
        elif isinstance(data, dict):
            index, values = list(data.keys()), list(data.values())
        elif isinstance(data, _np.ndarray):
            values = data.tolist()
        elif data is None:
            values = []
        elif isinstance(data, (str, _numbers.Number)):
            values = [data] * (len(index) if index is not None else 1)
        else:
            values = list(data)
        self.index = list(index) if index is not None else list(range(len(values)))
        if len(self.index) != len(values):
            raise ValueError(f"length of values ({len(values)}) does not match length of index ({len(self.index)})")
        self.dtype = _dtype_arg(dtype) or _infer_dtype(values)
        self._v = _cast(values, self.dtype)
        self.name = name

    def _like(self, values, index=None, name=None):
        return Series(values, index=self.index if index is None else index, name=self.name if name is None else name)

    # -- container
    def __len__(self):
        return len(self._v)

    def __iter__(self):
        return iter(self._v)

    def __contains__(self, label):
        return label in self.index

    @property
    def size(self):
        return len(self._v)

    @property
    def shape(self):
        return (len(self._v),)

    @property
    def empty(self):
        return not self._v

    @property
    def values(self):
        return self.to_numpy()

    def __getitem__(self, key):
        if isinstance(key, slice):
            return self.iloc[key]
        mask = _mask(key, len(self))
        if mask is not None:
            return self._take([i for i, m in enumerate(mask) if m])
        if isinstance(key, list):
            return self._take([self._pos(k) for k in key])
        return self._v[self._pos(key)]

    def __setitem__(self, key, value):
        mask = _mask(key, len(self))
        positions = [i for i, m in enumerate(mask) if m] if mask is not None else [self._pos(key)]
        for p in positions:
            self._v[p] = value
        self.dtype = _infer_dtype(self._v)
        self._v = _cast(self._v, self.dtype)

    def _pos(self, label):
        try:
            return self.index.index(label)
        except ValueError:
            raise KeyError(label) from None

    def _take(self, positions):
        return self._like([self._v[p] for p in positions], [self.index[p] for p in positions])

    @property
    def iloc(self):
        return _ILoc(self)

    @property
    def loc(self):
        return _Loc(self)

    def head(self, n=5):
        return self.iloc[:n]

    def tail(self, n=5):
        return self.iloc[_bi.max(len(self) - n, 0):]

    # -- conversion
    def to_numpy(self, dtype=None):
        """The values as a numpy array (numeric and bool columns)."""
        if self.dtype == "object":
            raise TypeError(f"column {self.name!r} holds strings, which pyw's numpy cannot store; use tolist()")
        return _np.array(self._v, dtype=dtype)

    def __array__(self):
        return self.to_numpy()

    def tolist(self):
        return list(self._v)

    to_list = tolist

    def to_dict(self):
        return dict(zip(self.index, self._v))

    def astype(self, dtype):
        conv = {"int64": int, "float64": float, "bool": _bi.bool, "object": lambda v: v}.get(_dtype_arg(dtype))
        if conv is None:
            conv = dtype
        return self._like([conv(v) for v in self._v])

    def copy(self):
        return self._like(list(self._v))

    # -- element-wise
    def apply(self, func, args=(), **kwargs):
        """func applied to every value."""
        return self._like([func(v, *args, **kwargs) for v in self._v])

    def map(self, arg, na_action=None):
        """Values mapped through a function, a dict or a Series."""
        if isinstance(arg, Series):
            arg = arg.to_dict()
        if isinstance(arg, dict):
            return self._like([arg.get(v, nan) for v in self._v])
        return self._like([v if na_action == "ignore" and isna(v) else arg(v) for v in self._v])

    def _binary(self, other, op):
        if isinstance(other, Series):
            if len(other) != len(self):
                raise ValueError("can only combine Series of the same length")
            rhs = other._v
        elif isinstance(other, (list, tuple, _np.ndarray)):
            rhs = list(other)
        else:
            return self._like([op(a, other) for a in self._v])
        return self._like([op(a, b) for a, b in zip(self._v, rhs)])

    def _rbinary(self, other, op):
        return self._like([op(other, a) for a in self._v])

    def __add__(self, o): return self._binary(o, _op.add)
    def __radd__(self, o): return self._rbinary(o, _op.add)
    def __sub__(self, o): return self._binary(o, _op.sub)
    def __rsub__(self, o): return self._rbinary(o, _op.sub)
    def __mul__(self, o): return self._binary(o, _op.mul)
    def __rmul__(self, o): return self._rbinary(o, _op.mul)
    def __truediv__(self, o): return self._binary(o, _div)
    def __rtruediv__(self, o): return self._rbinary(o, _div)
    def __floordiv__(self, o): return self._binary(o, _op.floordiv)
    def __mod__(self, o): return self._binary(o, _op.mod)
    def __pow__(self, o): return self._binary(o, _op.pow)
    def __rpow__(self, o): return self._rbinary(o, _op.pow)
    def __lt__(self, o): return self._binary(o, _op.lt)
    def __le__(self, o): return self._binary(o, _op.le)
    def __gt__(self, o): return self._binary(o, _op.gt)
    def __ge__(self, o): return self._binary(o, _op.ge)
    def __eq__(self, o): return self._binary(o, _op.eq)
    def __ne__(self, o): return self._binary(o, _op.ne)
    def __and__(self, o): return self._binary(o, lambda a, b: _bi.bool(a and b))
    def __or__(self, o): return self._binary(o, lambda a, b: _bi.bool(a or b))
    def __invert__(self): return self._like([not v for v in self._v])
    def __neg__(self): return self._like([-v for v in self._v])
    def __abs__(self): return self._like([abs(v) for v in self._v])

    __hash__ = None

    def abs(self):
        return abs(self)

    def round(self, decimals=0):
        return self._like([v if isna(v) else _bi.round(v, decimals) for v in self._v])

    def clip(self, lower=None, upper=None):
        def c(v):
            if lower is not None and v < lower:
                return lower
            if upper is not None and v > upper:
                return upper
            return v
        return self._like([c(v) for v in self._v])

    def between(self, left, right, inclusive="both"):
        lo = _op.le if inclusive in ("both", "left") else _op.lt
        hi = _op.le if inclusive in ("both", "right") else _op.lt
        return self._like([lo(left, v) and hi(v, right) for v in self._v])

    def isin(self, values):
        values = set(values)
        return self._like([v in values for v in self._v])

    # -- missing values
    def isna(self):
        return self._like([isna(v) for v in self._v])

    isnull = isna

    def notna(self):
        return self._like([not isna(v) for v in self._v])

    notnull = notna

    def dropna(self):
        return self[self.notna()]

    def fillna(self, value):
        return self._like([value if isna(v) else v for v in self._v])

    # -- reductions (missing values skipped)
    def _present(self):
        return [v for v in self._v if not isna(v)]

    def count(self):
        return len(self._present())

    def sum(self):
        return _bi.sum(self._present())

    def mean(self):
        v = self._present()
        return _bi.sum(v) / len(v) if v else nan

    def var(self, ddof=1):
        v = self._present()
        if len(v) <= ddof:
            return nan
        m = _bi.sum(v) / len(v)
        return _bi.sum((x - m) ** 2 for x in v) / (len(v) - ddof)

    def std(self, ddof=1):
        return _math.sqrt(self.var(ddof))

    def min(self):
        v = self._present()
        return _bi.min(v) if v else nan

    def max(self):
        v = self._present()
        return _bi.max(v) if v else nan

    def median(self):
        v = sorted(self._present())
        if not v:
            return nan
        h = len(v) // 2
        return v[h] if len(v) % 2 else (v[h - 1] + v[h]) / 2

    def quantile(self, q=0.5):
        v = sorted(self._present())
        if not v:
            return nan
        pos = q * (len(v) - 1)
        lo = int(_math.floor(pos))
        hi = _bi.min(lo + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (pos - lo)

    def idxmin(self):
        return _bi.min((v, i) for i, v in zip(self.index, self._v) if not isna(v))[1]

    def idxmax(self):
        return _bi.max((v, i) for i, v in zip(self.index, self._v) if not isna(v))[1]

    def cumsum(self):
        out, s = [], 0
        for v in self._v:
            s += v
            out.append(s)
        return self._like(out)

    def any(self):
        return _bi.any(self._v)

    def all(self):
        return _bi.all(self._v)

    def unique(self):
        seen = []
        for v in self._v:
            if v not in seen:
                seen.append(v)
        return seen

    def nunique(self):
        return len(set(self._present()))

    def value_counts(self, ascending=False):
        counts = {}
        for v in self._present():
            counts[v] = counts.get(v, 0) + 1
        items = sorted(counts.items(), key=lambda kv: kv[1], reverse=not ascending)
        return Series([c for _, c in items], index=[k for k, _ in items], name="count")

    def sort_values(self, ascending=True):
        order = sorted(range(len(self)), key=lambda i: self._v[i], reverse=not ascending)
        return self._take(order)

    def sort_index(self, ascending=True):
        order = sorted(range(len(self)), key=lambda i: self.index[i], reverse=not ascending)
        return self._take(order)

    def reset_index(self, drop=True):
        return Series(self._v, name=self.name)

    def describe(self):
        return Series([self.count(), self.mean(), self.std(), self.min(), self.quantile(0.25),
                       self.median(), self.quantile(0.75), self.max()],
                      index=["count", "mean", "std", "min", "25%", "50%", "75%", "max"], name=self.name)

    # -- display
    def __repr__(self):
        rows = _elided(len(self))
        cells = _fmt_column([self._v[r] for r in rows if r is not None], self.dtype)
        labels = [str(self.index[r]) for r in rows if r is not None]
        lw = _bi.max((len(s) for s in labels), default=0)
        vw = _bi.max((len(s) for s in cells), default=0)
        lines, it = [], iter(zip(labels, cells))
        for r in rows:
            if r is None:
                lines.append("...")
            else:
                label, cell = next(it)
                lines.append(f"{label:<{lw}}    {cell:>{vw}}")
        footer = []
        if self.name is not None:
            footer.append(f"Name: {self.name}")
        if len(self) > 60:
            footer.append(f"Length: {len(self)}")
        footer.append(f"dtype: {self.dtype}")
        return "\n".join(lines + [", ".join(footer)]) if lines else f"Series([], {', '.join(footer)})"

    __str__ = __repr__


def _div(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return nan if a == 0 or isna(a) else _math.copysign(float("inf"), a) * (1 if b >= 0 else -1)


def _dtype_arg(dtype):
    if dtype is None:
        return None
    return {float: "float64", int: "int64", _bi.bool: "bool", str: "object", object: "object",
            "float": "float64", "int": "int64", "str": "object"}.get(dtype, dtype if isinstance(dtype, str) else None)


def _mask(key, n):
    """The list of booleans a key selects with, or None when it is not a mask."""
    if isinstance(key, Series) and key.dtype == "bool":
        vals = key._v
    elif isinstance(key, _np.ndarray) and key.dtype == "bool":
        vals = key.tolist()
    elif isinstance(key, list) and key and _bi.all(isinstance(v, _bi.bool) for v in key):
        vals = key
    else:
        return None
    if len(vals) != n:
        raise IndexError(f"boolean index has {len(vals)} values, expected {n}")
    return vals


class _ILoc:
    """Positional selection: obj.iloc[3], obj.iloc[1:4], obj.iloc[[0, 2]]."""

    def __init__(self, obj):
        self._o = obj

    def __getitem__(self, key):
        o = self._o
        if isinstance(o, DataFrame) and isinstance(key, tuple):
            rows, col = key
            cols = o.columns[col] if isinstance(col, slice) else (
                [o.columns[c] for c in col] if isinstance(col, list) else o.columns[col])
            sub = o[cols]
            return sub.iloc[rows]
        if isinstance(key, slice):
            return o._take(list(range(len(o)))[key])
        if isinstance(key, list):
            return o._take(key)
        if isinstance(o, DataFrame):
            return o._row(key if key >= 0 else len(o) + key)
        return o._v[key]


class _Loc:
    """Label selection: obj.loc[label], obj.loc[mask], df.loc[mask, "col"]."""

    def __init__(self, obj):
        self._o = obj

    def __getitem__(self, key):
        o = self._o
        if isinstance(o, DataFrame) and isinstance(key, tuple):
            rows, cols = key
            sub = o.loc[rows] if not (isinstance(rows, slice) and rows == slice(None)) else o
            return sub[cols] if isinstance(sub, DataFrame) else sub[cols]
        mask = _mask(key, len(o))
        if mask is not None:
            return o._take([i for i, m in enumerate(mask) if m])
        if isinstance(key, list):
            return o._take([o._pos(k) for k in key])
        if isinstance(o, DataFrame):
            return o._row(o._pos(key))
        return o._v[o._pos(key)]


# ---- DataFrame ---------------------------------------------------------------------------------

class DataFrame:
    """A table of named, equally long columns sharing one index."""

    def __init__(self, data=None, columns=None, index=None):
        cols = {}
        if isinstance(data, DataFrame):
            cols = {k: s.copy() for k, s in data._c.items()}
            index = index or list(data.index)
        elif isinstance(data, dict):
            scalar = lambda v: isinstance(v, (str, _numbers.Number))  # noqa: E731 - broadcast to every row
            n = _bi.max((len(v) for v in data.values() if not scalar(v)), default=1)
            cols = {k: Series([v] * n if scalar(v) else v, name=k) for k, v in data.items()}
        elif isinstance(data, _np.ndarray):
            rows = data.tolist() if data.ndim == 2 else [[v] for v in data.tolist()]
            columns = columns or list(range(len(rows[0]) if rows else 0))
            cols = {c: Series([r[j] for r in rows], name=c) for j, c in enumerate(columns)}
        elif data is not None:
            rows = list(data)
            if rows and isinstance(rows[0], dict):
                keys = columns or list(dict.fromkeys(k for r in rows for k in r))
                cols = {k: Series([r.get(k, nan) for r in rows], name=k) for k in keys}
            else:
                columns = columns or list(range(len(rows[0]) if rows else 0))
                cols = {c: Series([r[j] for r in rows], name=c) for j, c in enumerate(columns)}
        if columns is not None and isinstance(data, dict):
            cols = {c: cols[c] for c in columns}
        n = len(next(iter(cols.values()))) if cols else 0
        self.index = list(index) if index is not None else list(range(n))
        for k, s in cols.items():
            if len(s) != len(self.index):
                raise ValueError(f"column {k!r} has {len(s)} values, expected {len(self.index)}")
            s.index, s.name = self.index, k
        self._c = cols

    def _new(self, cols, index):
        df = DataFrame.__new__(DataFrame)
        df.index = list(index)
        df._c = {}
        for k, s in cols.items():
            s = Series(s._v, index=df.index, name=k) if isinstance(s, Series) else Series(s, index=df.index, name=k)
            df._c[k] = s
        return df

    # -- shape
    @property
    def columns(self):
        return list(self._c)

    @columns.setter
    def columns(self, names):
        names = list(names)
        if len(names) != len(self._c):
            raise ValueError(f"expected {len(self._c)} column names, got {len(names)}")
        self._c = {n: Series(s._v, index=self.index, name=n) for n, s in zip(names, self._c.values())}

    @property
    def shape(self):
        return (len(self.index), len(self._c))

    @property
    def size(self):
        return len(self.index) * len(self._c)

    @property
    def empty(self):
        return not self.index or not self._c

    @property
    def dtypes(self):
        return Series([s.dtype for s in self._c.values()], index=self.columns)

    def __len__(self):
        return len(self.index)

    def __iter__(self):
        return iter(self._c)

    def __contains__(self, col):
        return col in self._c

    # -- selection
    def __getitem__(self, key):
        if isinstance(key, slice):
            return self.iloc[key]
        mask = _mask(key, len(self))
        if mask is not None:
            return self._take([i for i, m in enumerate(mask) if m])
        if isinstance(key, list):
            missing = [k for k in key if k not in self._c]
            if missing:
                raise KeyError(f"columns not found: {missing}")
            return self._new({k: self._c[k] for k in key}, self.index)
        if key not in self._c:
            raise KeyError(f"{key!r} is not a column; the columns are {self.columns}")
        return self._c[key]

    def __getattr__(self, name):
        cols = self.__dict__.get("_c", {})
        if name in cols:
            return cols[name]
        raise AttributeError(f"'DataFrame' object has no attribute {name!r}")

    def __setitem__(self, key, value):
        if isinstance(value, Series):
            if len(value) != len(self):
                raise ValueError(f"column has {len(value)} values, expected {len(self)}")
            value = value._v
        elif isinstance(value, (str, _numbers.Number)):
            value = [value] * len(self)
        else:
            value = list(value)
        if not self._c and not self.index:
            self.index = list(range(len(value)))
        self._c[key] = Series(value, index=self.index, name=key)

    def __delitem__(self, key):
        del self._c[key]

    def _pos(self, label):
        try:
            return self.index.index(label)
        except ValueError:
            raise KeyError(label) from None

    def _take(self, positions):
        return self._new({k: [s._v[p] for p in positions] for k, s in self._c.items()},
                         [self.index[p] for p in positions])

    def _row(self, p):
        return Series([s._v[p] for s in self._c.values()], index=self.columns, name=self.index[p])

    @property
    def iloc(self):
        return _ILoc(self)

    @property
    def loc(self):
        return _Loc(self)

    def head(self, n=5):
        return self.iloc[:n]

    def tail(self, n=5):
        return self.iloc[_bi.max(len(self) - n, 0):]

    # -- transformation
    def copy(self):
        return self._new(self._c, self.index)

    def drop(self, labels=None, columns=None, axis=0):
        if columns is None and axis in (1, "columns"):
            columns = labels
        if columns is not None:
            columns = [columns] if not isinstance(columns, list) else columns
            return self._new({k: s for k, s in self._c.items() if k not in columns}, self.index)
        labels = [labels] if not isinstance(labels, list) else labels
        return self._take([i for i, l in enumerate(self.index) if l not in labels])

    def rename(self, columns=None):
        columns = columns or {}
        get = columns if callable(columns) else (lambda k: columns.get(k, k))
        return self._new({get(k): s for k, s in self._c.items()}, self.index)

    def assign(self, **cols):
        df = self.copy()
        for k, v in cols.items():
            df[k] = v(df) if callable(v) else v
        return df

    def apply(self, func, axis=0):
        """func of every column (axis=0) or of every row as a Series (axis=1)."""
        if axis in (1, "columns"):
            return Series([func(self._row(p)) for p in range(len(self))], index=self.index)
        return Series([func(s) for s in self._c.values()], index=self.columns)

    def sort_values(self, by, ascending=True):
        by = [by] if not isinstance(by, list) else by
        order = sorted(range(len(self)), key=lambda i: tuple(self._c[b]._v[i] for b in by), reverse=not ascending)
        return self._take(order)

    def reset_index(self, drop=True):
        return self._new(self._c, range(len(self)))

    def dropna(self):
        return self._take([p for p in range(len(self)) if not _bi.any(isna(s._v[p]) for s in self._c.values())])

    def fillna(self, value):
        return self._new({k: s.fillna(value) for k, s in self._c.items()}, self.index)

    def isna(self):
        return self._new({k: s.isna() for k, s in self._c.items()}, self.index)

    isnull = isna

    def notna(self):
        return self._new({k: s.notna() for k, s in self._c.items()}, self.index)

    notnull = notna

    def iterrows(self):
        for p in range(len(self)):
            yield self.index[p], self._row(p)

    def itertuples(self, index=True):
        for p in range(len(self)):
            vals = tuple(s._v[p] for s in self._c.values())
            yield (self.index[p],) + vals if index else vals

    # -- reductions over the numeric columns, one value per column
    def _reduce(self, name):
        cols = {k: s for k, s in self._c.items() if s.dtype != "object"}
        return Series([getattr(s, name)() for s in cols.values()], index=list(cols))

    def sum(self): return self._reduce("sum")
    def mean(self): return self._reduce("mean")
    def std(self): return self._reduce("std")
    def var(self): return self._reduce("var")
    def min(self): return self._reduce("min")
    def max(self): return self._reduce("max")
    def median(self): return self._reduce("median")
    def count(self): return Series([s.count() for s in self._c.values()], index=self.columns)

    def describe(self):
        cols = {k: s.describe() for k, s in self._c.items() if s.dtype != "object"}
        return self._new(cols, ["count", "mean", "std", "min", "25%", "50%", "75%", "max"])

    # -- conversion
    def to_numpy(self, dtype=None):
        """The table as a 2-D numpy array (numeric and bool columns only)."""
        strings = [k for k, s in self._c.items() if s.dtype == "object"]
        if strings:
            raise TypeError(f"columns {strings} hold strings, which pyw's numpy cannot store; select numeric columns first")
        rows = [[s._v[p] for s in self._c.values()] for p in range(len(self))]
        return _np.array(rows, dtype=dtype) if rows else _np.zeros((0, len(self._c)))

    @property
    def values(self):
        return self.to_numpy()

    def to_dict(self, orient="dict"):
        if orient == "list":
            return {k: s.tolist() for k, s in self._c.items()}
        if orient == "records":
            return [dict(zip(self.columns, (s._v[p] for s in self._c.values()))) for p in range(len(self))]
        return {k: s.to_dict() for k, s in self._c.items()}

    def to_csv(self, path_or_buf=None, sep=",", index=True, header=True):
        """CSV text, written to path_or_buf when given (returns None then)."""
        out = _io.StringIO()
        w = _csv.writer(out, delimiter=sep, lineterminator="\n")
        if header:
            w.writerow(([""] if index else []) + self.columns)
        for p in range(len(self)):
            vals = ["" if isna(s._v[p]) else s._v[p] for s in self._c.values()]
            w.writerow(([self.index[p]] if index else []) + vals)
        if path_or_buf is None:
            return out.getvalue()
        if isinstance(path_or_buf, str):
            with open(path_or_buf, "w", encoding="utf-8") as f:
                f.write(out.getvalue())
        else:
            path_or_buf.write(out.getvalue())

    # -- display
    def __repr__(self):
        if not self._c:
            return f"Empty DataFrame\nColumns: []\nIndex: {self.index}"
        rows = _elided(len(self))
        shown = [r for r in rows if r is not None]
        labels = [""] + [str(self.index[r]) for r in shown]
        columns = []
        for k, s in self._c.items():
            cells = [str(k)] + _fmt_column([s._v[r] for r in shown], s.dtype)
            columns.append(cells)
        lw = _bi.max(len(x) for x in labels)
        widths = [_bi.max(len(x) for x in c) for c in columns]
        # numbers keep a sign slot, so a string column sits one space closer, as in pandas
        seps = [" " if s.dtype == "object" else "  " for s in self._c.values()]
        lines = []
        it = 0
        for r in [0] + rows:
            if r is None:
                lines.append(" " * lw + "".join(sep + "...".rjust(w) for sep, w in zip(seps, widths)))
                continue
            line = labels[it].ljust(lw) + "".join(sep + c[it].rjust(w) for sep, c, w in zip(seps, columns, widths))
            lines.append(line)
            it += 1
        if len(self) > 60:
            lines.append(f"\n[{len(self)} rows x {len(self._c)} columns]")
        return "\n".join(lines)

    __str__ = __repr__


# ---- input -------------------------------------------------------------------------------------

def _parse(text, decimal):
    """int, float or the original string."""
    t = text.strip()
    if t in NA_VALUES:
        return nan
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t.replace(decimal, ".") if decimal != "." else t)
    except ValueError:
        pass
    low = t.lower()
    if low in ("true", "false"):
        return low == "true"
    return text


def read_csv(filepath_or_buffer, sep=",", delimiter=None, header="infer", names=None, usecols=None,
             skiprows=None, nrows=None, comment=None, decimal=".", skipinitialspace=False,
             index_col=None, encoding="utf-8"):
    """A DataFrame from a delimited text file (a path or a file-like object).

    Values are parsed as int, then float, then kept as strings; empty cells and
    NA markers ("NA", "NaN", "null", ...) become NaN. ``sep=r"\\s+"`` splits on runs
    of whitespace.
    """
    if hasattr(filepath_or_buffer, "read"):
        text = filepath_or_buffer.read()
    else:
        with open(filepath_or_buffer, encoding=encoding) as f:
            text = f.read()
    text = text.lstrip("﻿")
    sep = delimiter if delimiter is not None else sep
    lines = text.splitlines()
    if comment:
        lines = [l.split(comment, 1)[0] for l in lines]
    if skiprows is not None:
        skip = set(range(skiprows)) if isinstance(skiprows, int) else set(skiprows)
        lines = [l for i, l in enumerate(lines) if i not in skip]
    lines = [l for l in lines if l.strip()]
    if sep in (r"\s+", " +") or sep is None:
        records = [l.split() for l in lines]
    else:
        records = list(_csv.reader(lines, delimiter=sep, skipinitialspace=skipinitialspace))

    if names is not None:
        cols = list(names)
        if header == 0:
            records = records[1:]
    elif header is None:
        cols = list(range(_bi.max((len(r) for r in records), default=0)))
    else:
        h = 0 if header == "infer" else header
        cols = [c.strip() for c in records[h]]
        records = records[h + 1:]
    if nrows is not None:
        records = records[:nrows]

    data = {c: [] for c in cols}
    for r in records:
        for j, c in enumerate(cols):
            data[c].append(_parse(r[j], decimal) if j < len(r) else nan)
    if usecols is not None:
        keep = [cols[u] if isinstance(u, int) else u for u in usecols]
        data = {c: data[c] for c in cols if c in keep}
    df = DataFrame(data)
    if index_col is not None:
        key = cols[index_col] if isinstance(index_col, int) else index_col
        idx = df[key].tolist()
        df = df.drop(columns=key)
        df = df._new(df._c, idx)
    return df


def concat(objs, ignore_index=False):
    """Rows of several DataFrames (or values of several Series) one after the other."""
    objs = list(objs)
    if _bi.all(isinstance(o, Series) for o in objs):
        vals = [v for o in objs for v in o._v]
        idx = None if ignore_index else [i for o in objs for i in o.index]
        return Series(vals, index=idx, name=objs[0].name if objs else None)
    cols = list(dict.fromkeys(c for o in objs for c in o.columns))
    data = {c: [v for o in objs for v in (o._c[c]._v if c in o._c else [nan] * len(o))] for c in cols}
    idx = None if ignore_index else [i for o in objs for i in o.index]
    return DataFrame(data, index=idx)
