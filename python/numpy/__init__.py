"""Minimal numpy for the pyw wasm interpreter.

Every computation runs in the C++ core (``_pyw``, bound by rosetta from
include/pyw/ndarray.h). This module only adapts Python idioms to it:
operators, indexing, keyword arguments and scalar results.

Differences from numpy worth knowing:
  * dtypes are float64, int64 and bool only;
  * slicing returns a copy, not a view (``a[1:3][0] = 5`` does not write into
    ``a``; ``a[1, 0] = 5`` and ``a[1:3, 0] = v`` do).
"""

import builtins as _bi
import math as _math
import numbers as _numbers

import _pyw

__version__ = "0.1.0+pyw"

pi = _math.pi
e = _math.e
inf = float("inf")
nan = float("nan")
newaxis = None
euler_gamma = 0.5772156649015329


# ---- dtypes -------------------------------------------------------------------------

class float64(float):
    """float64 scalar type (a Python float)."""


class int64(int):
    """int64 scalar type (a Python int)."""


class bool_(int):
    """bool scalar type."""

    def __new__(cls, v=False):
        return builtins_bool(v)


builtins_bool = _bi.bool
float32 = float64
float_ = float64
double = float64
int32 = int64
int_ = int64
intp = int64

_DTYPE_NAMES = {
    "float64": "float64", "float": "float64", "f8": "float64", "float32": "float64", "f4": "float64",
    "double": "float64", "int64": "int64", "int": "int64", "i8": "int64", "int32": "int64",
    "i4": "int64", "bool": "bool", "?": "bool", "b1": "bool",
}


def _dtype_name(dt):
    if dt is None:
        return None
    if isinstance(dt, dtype):
        return dt.name
    if dt in (float, float64, float32):
        return "float64"
    if dt in (int, int64, int32):
        return "int64"
    if dt in (_bi.bool, bool_):
        return "bool"
    if isinstance(dt, str) and dt in _DTYPE_NAMES:
        return _DTYPE_NAMES[dt]
    raise TypeError(f"data type {dt!r} not understood (supported: float64, int64, bool)")


class dtype:
    """Element type of an ndarray: float64, int64 or bool."""

    def __init__(self, name):
        self.name = _dtype_name(name)

    @property
    def kind(self):
        return {"float64": "f", "int64": "i", "bool": "b"}[self.name]

    @property
    def type(self):
        return {"float64": float64, "int64": int64, "bool": bool_}[self.name]

    def __eq__(self, other):
        try:
            return self.name == _dtype_name(other)
        except TypeError:
            return False

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"dtype('{self.name}')"

    def __str__(self):
        return self.name


# ---- conversion -----------------------------------------------------------------------

def _scalar(v, dt):
    if dt == "bool":
        return _bi.bool(v)
    if dt == "int64":
        return int(v)
    return float(v)


def _scalar_dtype(v):
    if isinstance(v, (_bi.bool, bool_)):
        return "bool"
    if isinstance(v, _numbers.Integral):
        return "int64"
    if isinstance(v, _numbers.Real):
        return "float64"
    raise TypeError(f"unsupported element {v!r} of type {type(v).__name__}")


def _flatten_nested(obj):
    """(flat values, shape, dtype) of a scalar or nested sequence."""
    if isinstance(obj, ndarray):
        return obj._a.data(), list(obj._a.shape()), obj._a.dtype()
    if isinstance(obj, (_numbers.Number, _bi.bool)):
        return [float(obj)], [], _scalar_dtype(obj)
    if isinstance(obj, (str, bytes)):
        raise TypeError("string arrays are not supported")
    items = list(obj)
    if not items:
        return [], [0], "float64"
    parts = [_flatten_nested(it) for it in items]
    shape0 = parts[0][1]
    flat, kinds = [], set()
    for vals, shp, dt in parts:
        if shp != shape0:
            raise ValueError("setting an array element with a sequence: inhomogeneous shape")
        flat.extend(vals)
        kinds.add(dt)
    dt = "float64" if "float64" in kinds else ("int64" if "int64" in kinds else "bool")
    return flat, [len(items)] + shape0, dt


def _core(x):
    """The C++ NDArray behind x (an ndarray, scalar or nested sequence)."""
    if isinstance(x, ndarray):
        return x._a
    vals, shape, dt = _flatten_nested(x)
    return _pyw.NDArray(vals, shape, dt)


def _wrap(c):
    """ndarray for a C++ result, or a Python scalar for a 0-d one."""
    if c.ndim() == 0:
        return _scalar(c.item(0), c.dtype())
    out = ndarray.__new__(ndarray)
    out._a = c
    return out


def _wrap_array(c):
    out = ndarray.__new__(ndarray)
    out._a = c
    return out


def _row(c, shape, dt):
    """ndarray of a C++ array whose shape and dtype are already known."""
    out = ndarray.__new__(ndarray)
    out._a = c
    out._m = (c, shape, dt)
    return out


def _is_scalar_input(x):
    return isinstance(x, (_numbers.Number, _bi.bool)) and not isinstance(x, ndarray)


def _shape_arg(shape):
    if isinstance(shape, (_numbers.Integral,)):
        return [int(shape)]
    return [int(s) for s in shape]


def _axis(axis, ndim):
    if axis is None:
        return None
    if isinstance(axis, tuple):
        raise NotImplementedError("reductions over several axes at once are not supported; reduce one axis at a time")
    return int(axis)


# ---- ndarray ----------------------------------------------------------------------------

class ndarray:
    """N-dimensional array backed by the C++ pyw::NDArray."""

    __array_priority__ = 100

    def __init__(self, shape, dtype=float):
        self._a = _pyw.full(_shape_arg(shape), 0.0, _dtype_name(dtype))

    # -- description
    @property
    def shape(self):
        return tuple(self._a.shape())

    @shape.setter
    def shape(self, value):
        self._a = self._a.reshape(list(_shape_arg(value)))

    @property
    def ndim(self):
        return self._a.ndim()

    @property
    def size(self):
        return self._a.size()

    @property
    def dtype(self):
        return dtype(self._a.dtype())

    @property
    def itemsize(self):
        return 1 if self._a.dtype() == "bool" else 8

    @property
    def nbytes(self):
        return self.itemsize * self.size

    @property
    def T(self):
        return _wrap_array(self._a.transpose())

    @property
    def flat(self):
        return iter(self.ravel())

    def __len__(self):
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __iter__(self):
        if self.ndim == 0:
            raise TypeError("iteration over a 0-d array")
        dt = self._a.dtype()
        if self.ndim == 1:
            return iter([_scalar(v, dt) for v in self._a.data()])
        # the data is read once and every row built from its slice (for row in a: is common)
        shape = list(self._a.shape())
        rest = shape[1:]
        data = self._a.data()
        step = len(data) // shape[0] if shape[0] else 0
        if len(rest) == 1:
            if dt != "float64":
                data = [_scalar(v, dt) for v in data]
            return (_LazyRow._make(data[k * step:(k + 1) * step], dt) for k in range(shape[0]))
        return (_row(_pyw.NDArray(data[k * step:(k + 1) * step], rest, dt), tuple(rest), dt) for k in range(shape[0]))

    def __repr__(self):
        return self._a.repr()

    def __str__(self):
        return self._a.to_string()

    def __format__(self, spec):
        if self.size == 1:
            return format(self.item(), spec)
        return format(str(self), spec)

    def _single(self, what):
        if self.size != 1:
            raise ValueError(f"only size-1 arrays can be converted to Python {what}")
        return self._a.item(0)

    def __float__(self):
        return float(self._single("scalars"))

    def __int__(self):
        return int(self._single("scalars"))

    def __index__(self):
        if self._a.dtype() != "int64":
            raise TypeError("only integer arrays can be used as an index")
        return int(self._single("scalars"))

    def __bool__(self):
        if self.size != 1:
            raise ValueError("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()")
        return self._a.item(0) != 0

    def __array__(self):
        return self

    # -- conversion
    def tolist(self):
        dt = self._a.dtype()
        vals = [_scalar(v, dt) for v in self._a.data()]
        shape = self.shape
        if not shape:
            return vals[0]

        def build(off, dim):
            n = shape[dim]
            if dim == len(shape) - 1:
                return vals[off:off + n]
            step = 1
            for s in shape[dim + 1:]:
                step *= s
            return [build(off + i * step, dim + 1) for i in range(n)]

        return build(0, 0)

    def item(self, *args):
        if not args:
            return _scalar(self._single("scalars"), self._a.dtype())
        if len(args) == 1:
            return _scalar(self._a.item(int(args[0])), self._a.dtype())
        flat = 0
        for i, s in zip(args, self.shape):
            flat = flat * s + (i % s)
        return _scalar(self._a.item(flat), self._a.dtype())

    def astype(self, dt):
        return _wrap_array(self._a.astype(_dtype_name(dt)))

    def copy(self):
        return _wrap_array(self._a.copy())

    def fill(self, value):
        self._a = _pyw.full(list(self._a.shape()), float(value), self._a.dtype())

    # -- shape
    def reshape(self, *shape, order="C"):
        if len(shape) == 1 and not isinstance(shape[0], _numbers.Integral):
            shape = tuple(shape[0])
        return _wrap_array(self._a.reshape([int(s) for s in shape]))

    def flatten(self):
        return _wrap_array(self._a.flatten())

    ravel = flatten

    def transpose(self, *axes):
        if not axes or axes == (None,):
            return _wrap_array(self._a.transpose())
        if len(axes) == 1 and not isinstance(axes[0], _numbers.Integral):
            axes = tuple(axes[0])
        nd = self.ndim
        return _wrap_array(self._a.permute([a % nd for a in axes]))

    def squeeze(self):
        return _wrap(self._a.squeeze())

    def swapaxes(self, a1, a2):
        axes = list(range(self.ndim))
        axes[a1], axes[a2] = axes[a2], axes[a1]
        return _wrap_array(self._a.permute(axes))

    # -- indexing
    def _normalize_key(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        nd = self.ndim
        n_real = _bi.sum(1 for k in key if k is not None and k is not Ellipsis)
        out = []
        for k in key:
            if k is Ellipsis:
                out.extend([slice(None)] * (nd - n_real))
                n_real = nd  # a second Ellipsis expands to nothing
            else:
                out.append(k)
        return out

    @staticmethod
    def _is_fancy(k):
        return isinstance(k, (ndarray, list))

    def _basic_ranges(self, key):
        """(starts, stops, steps, drop, newaxis positions) for an int/slice key."""
        shape = self.shape
        starts, stops, steps, drop, newaxes = [], [], [], [], []
        axis = 0
        out_axis = 0
        for k in key:
            if k is None:
                newaxes.append(out_axis)
                out_axis += 1
                continue
            if axis >= len(shape):
                raise IndexError(f"too many indices for array: array is {len(shape)}-dimensional")
            n = shape[axis]
            if isinstance(k, slice):
                s, t, st = k.indices(n)
                starts.append(s); stops.append(t); steps.append(st); drop.append(0)
                out_axis += 1
            else:
                i = int(k.__index__() if hasattr(k, "__index__") else k)
                if i < -n or i >= n:
                    raise IndexError(f"index {i} is out of bounds for axis {axis} with size {n}")
                i %= n
                starts.append(i); stops.append(i + 1); steps.append(1); drop.append(1)
            axis += 1
        return starts, stops, steps, drop, newaxes

    def _meta(self):
        """(shape tuple, dtype name) of the C++ array, cached for as long as _a is the same
        object (every reshape or astype makes a new one)."""
        m = self.__dict__.get("_m")
        if m is None or m[0] is not self._a:
            m = self._m = (self._a, tuple(self._a.shape()), self._a.dtype())
        return m[1], m[2]

    def _flat_index(self, key):
        """Flat index of a[i] (1-D) or a[i, j, ...] given plain ints for every axis; None otherwise."""
        shape = self._meta()[0]
        if type(key) is int:
            key = (key,)
        elif type(key) is not tuple:
            return None
        if len(key) != len(shape) or not shape:
            return None
        flat = 0
        for k, n in zip(key, shape):
            if type(k) is not int or not -n <= k < n:
                return None  # the general path reports the error
            flat = flat * n + (k % n)
        return flat

    def __getitem__(self, key):
        # fast paths for one element and for one row by plain ints: the loop idioms
        # (for i ...: a[i], a[i, j], a[i][0]) would otherwise pay the general slicing.
        # a[i] on a 1-D array is inlined: it is the innermost operation of most loops.
        a = self._a
        m = self.__dict__.get("_m")
        if m is None or m[0] is not a:
            m = self._m = (a, tuple(a.shape()), a.dtype())
        if type(key) is int and len(m[1]) == 1 and -m[1][0] <= key < m[1][0]:
            v = a.item(key)
            dt = m[2]
            return v if dt == "float64" else (int(v) if dt == "int64" else _bi.bool(v))
        flat = self._flat_index(key)
        if flat is not None:
            return _scalar(self._a.item(flat), self._meta()[1])
        if type(key) is int:
            shape = self._meta()[0]
            if len(shape) > 1 and -shape[0] <= key < shape[0]:
                i = key % shape[0]
                nd = len(shape)
                return _wrap_array(self._a.select([i] + [0] * (nd - 1), [i + 1] + list(shape[1:]), [1] * nd,
                                                  [1] + [0] * (nd - 1)))
        key = self._normalize_key(key)
        fancy = [i for i, k in enumerate(key) if self._is_fancy(k)]
        if fancy:
            return self._fancy_get(key, fancy)
        starts, stops, steps, drop, newaxes = self._basic_ranges(key)
        c = self._a.select(starts, stops, steps, drop)
        for pos in newaxes:
            c = c.expand_dims(pos)
        return _wrap(c)

    def _fancy_get(self, key, fancy):
        if len(key) == 1:
            idx = asarray(key[0])
            if idx.dtype == "bool":
                if idx.shape != self.shape and idx.size == self.shape[0] and self.ndim > 1:
                    return self[nonzero(idx)[0]]
                return _wrap_array(self._a.compress(idx._a))
            flat_idx = [int(v) for v in idx._a.data()]
            c = self._a.take(flat_idx, 0)
            return _wrap_array(c.reshape(list(idx.shape) + list(self.shape[1:])))
        if len(fancy) == len(key) == self.ndim:
            # pointwise integer arrays: a[[i0, i1], [j0, j1]]
            arrs = [asarray(k) for k in key]
            n = arrs[0].size
            flat = []
            for p in range(n):
                f = 0
                for dim, arr in zip(self.shape, arrs):
                    f = f * dim + (int(arr._a.item(p)) % dim)
                flat.append(f)
            return _wrap_array(self._a.flatten().take(flat, 0).reshape(list(arrs[0].shape)))
        if len(fancy) != 1:
            raise IndexError("only one integer/boolean array index per subscript is supported")
        fpos = fancy[0]
        idx = asarray(key[fpos])
        if idx.dtype == "bool":
            idx = nonzero(idx)[0]
        basic = list(key)
        basic[fpos] = slice(None)
        sub = self[tuple(basic)]
        # position of the fancy axis in sub: count kept axes before it
        axis = _bi.sum(1 for k in key[:fpos] if k is None or isinstance(k, slice))
        return _wrap_array(sub._a.take([int(v) for v in idx._a.data()], axis))

    def __setitem__(self, key, value):
        if isinstance(value, (_numbers.Number, _bi.bool)) and not isinstance(value, ndarray):
            flat = self._flat_index(key)
            if flat is not None:  # one element: a[i, j] = v
                self._a.set_item(flat, float(value))
                return
        key = self._normalize_key(key)
        fancy = [i for i, k in enumerate(key) if self._is_fancy(k)]
        val = _core(value)
        if fancy:
            if len(key) == 1:
                idx = asarray(key[0])
                if idx.dtype == "bool" and idx.size == self.size:
                    self._a.put_mask(idx._a, val)
                    return
                if idx.dtype == "bool":
                    idx = nonzero(idx)[0]
                vals = val.broadcast_to([idx.size] + list(self.shape[1:])) if val.size() != 1 or self.ndim > 1 else val
                for n, i in enumerate(int(v) for v in idx._a.data()):
                    row = _wrap_array(vals).__getitem__(n) if vals.size() != 1 else value
                    self[i] = row
                return
            raise IndexError("fancy assignment supports a single index array (a[idx] = v or a[mask] = v)")
        if _bi.any(k is None for k in key):
            key = [k for k in key if k is not None]
        starts, stops, steps, drop, _ = self._basic_ranges(key)
        self._a.assign(starts, stops, steps, drop, val)

    # -- arithmetic
    def _bin(self, other, op):
        if isinstance(other, (str, bytes)):
            return NotImplemented
        return _wrap(getattr(self._a, op)(_core(other)))

    def _rbin(self, other, op):
        return _wrap(getattr(_core(other), op)(self._a))

    def _ibin(self, other, op):
        r = getattr(self._a, op)(_core(other))
        if r.dtype() != self._a.dtype():
            if r.dtype() == "float64":
                raise TypeError(f"Cannot cast ufunc '{op}' output from dtype('float64') to "
                                f"dtype('{self._a.dtype()}') with casting rule 'same_kind'")
            r = r.astype(self._a.dtype())
        self._a = r.broadcast_to(list(self._a.shape())) if r.shape() != self._a.shape() else r
        return self

    def __add__(self, o): return self._bin(o, "add")
    def __radd__(self, o): return self._rbin(o, "add")
    def __iadd__(self, o): return self._ibin(o, "add")
    def __sub__(self, o): return self._bin(o, "sub")
    def __rsub__(self, o): return self._rbin(o, "sub")
    def __isub__(self, o): return self._ibin(o, "sub")
    def __mul__(self, o): return self._bin(o, "mul")
    def __rmul__(self, o): return self._rbin(o, "mul")
    def __imul__(self, o): return self._ibin(o, "mul")
    def __truediv__(self, o): return self._bin(o, "div")
    def __rtruediv__(self, o): return self._rbin(o, "div")
    def __itruediv__(self, o): return self._ibin(o, "div")
    def __floordiv__(self, o): return self._bin(o, "floordiv")
    def __rfloordiv__(self, o): return self._rbin(o, "floordiv")
    def __ifloordiv__(self, o): return self._ibin(o, "floordiv")
    def __mod__(self, o): return self._bin(o, "mod")
    def __rmod__(self, o): return self._rbin(o, "mod")
    def __imod__(self, o): return self._ibin(o, "mod")
    def __pow__(self, o): return self._bin(o, "pow")
    def __rpow__(self, o): return self._rbin(o, "pow")
    def __ipow__(self, o): return self._ibin(o, "pow")
    def __matmul__(self, o): return _wrap(self._a.dot(_core(o)))
    def __rmatmul__(self, o): return _wrap(_core(o).dot(self._a))
    def __lt__(self, o): return self._bin(o, "lt")
    def __le__(self, o): return self._bin(o, "le")
    def __gt__(self, o): return self._bin(o, "gt")
    def __ge__(self, o): return self._bin(o, "ge")
    def __eq__(self, o): return self._bin(o, "eq")
    def __ne__(self, o): return self._bin(o, "ne")

    def __and__(self, o): return self._logic(o, "logical_and")
    def __or__(self, o): return self._logic(o, "logical_or")
    def __xor__(self, o): return self._logic(o, "logical_xor")
    __rand__ = __and__
    __ror__ = __or__
    __rxor__ = __xor__

    def _logic(self, o, op):
        oc = _core(o)
        if self._a.dtype() != "bool" or oc.dtype() != "bool":
            raise TypeError("bitwise operators are only supported on bool arrays (use logical_and / logical_or)")
        return _wrap(getattr(self._a, op)(oc))

    def __invert__(self):
        if self._a.dtype() != "bool":
            raise TypeError("~ is only supported on bool arrays")
        return _wrap(self._a.logical_not())

    def __neg__(self): return _wrap(self._a.apply("negative"))
    def __pos__(self): return self.copy()
    def __abs__(self): return _wrap(self._a.apply("abs"))

    __hash__ = None

    # -- reductions
    def _reduce(self, op, axis, ddof=0, keepdims=False):
        if axis is None:
            if op in ("sum", "prod", "min", "max") and self._a.dtype() != "float64":
                r = {"sum": self._a.sum, "prod": self._a.prod, "min": self._a.min, "max": self._a.max}[op]()
                return int(r)
            r = {"sum": self._a.sum, "prod": self._a.prod, "mean": self._a.mean, "min": self._a.min,
                 "max": self._a.max, "any": self._a.any, "all": self._a.all, "median": self._a.median,
                 "argmin": self._a.argmin, "argmax": self._a.argmax}.get(op)
            if r is not None:
                return r()
            if op == "var":
                return self._a.var(ddof)
            if op == "std":
                return self._a.stddev(ddof)
            if op == "ptp":
                return self._a.max() - self._a.min()
            raise ValueError(op)
        ax = _axis(axis, self.ndim)
        c = self._a.reduce(op, ax, ddof)
        if keepdims:
            c = c.expand_dims(ax if ax >= 0 else ax + self.ndim)
        return _wrap(c)

    def sum(self, axis=None, keepdims=False): return self._reduce("sum", axis, keepdims=keepdims)
    def prod(self, axis=None, keepdims=False): return self._reduce("prod", axis, keepdims=keepdims)
    def mean(self, axis=None, keepdims=False): return self._reduce("mean", axis, keepdims=keepdims)
    def var(self, axis=None, ddof=0, keepdims=False): return self._reduce("var", axis, ddof, keepdims)
    def std(self, axis=None, ddof=0, keepdims=False): return self._reduce("std", axis, ddof, keepdims)
    def min(self, axis=None, keepdims=False): return self._reduce("min", axis, keepdims=keepdims)
    def max(self, axis=None, keepdims=False): return self._reduce("max", axis, keepdims=keepdims)
    def ptp(self, axis=None): return self._reduce("ptp", axis)
    def argmin(self, axis=None): return self._reduce("argmin", axis)
    def argmax(self, axis=None): return self._reduce("argmax", axis)
    def any(self, axis=None): return self._reduce("any", axis)
    def all(self, axis=None): return self._reduce("all", axis)

    def cumsum(self, axis=None):
        return _wrap_array(self._a.cumsum(0 if axis is None else axis, axis is None))

    def cumprod(self, axis=None):
        return _wrap_array(self._a.cumprod(0 if axis is None else axis, axis is None))

    def dot(self, other):
        return _wrap(self._a.dot(_core(other)))

    def clip(self, a_min=None, a_max=None):
        return _wrap_array(self._a.clip(-inf if a_min is None else float(a_min), inf if a_max is None else float(a_max)))

    def round(self, decimals=0):
        return _wrap_array(self._a.round(decimals))

    def sort(self, axis=-1):
        self._a = self._a.sort(axis)

    def argsort(self, axis=-1):
        return _wrap_array(self._a.argsort(axis))

    def trace(self):
        return self._a.trace()

    def diagonal(self):
        return _wrap_array(self._a.diagonal())

    def nonzero(self):
        return nonzero(self)


class _LazyRow(ndarray):
    """A row of a 2-D array met by iteration: its values stay a Python list, so row[i] is a
    list read, and the C++ array is only made when anything else needs it. Every write goes
    through that C++ array, so once it exists the list is no longer read."""

    @staticmethod
    def _make(vals, dt):
        r = object.__new__(_LazyRow)
        r._vals = vals
        r._dt = dt
        return r

    def __getattr__(self, name):
        if name == "_a":
            vals = self.__dict__["_vals"]
            c = _pyw.NDArray([float(v) for v in vals], [len(vals)], self.__dict__["_dt"])
            self._a = c
            return c
        raise AttributeError(name)

    def __getitem__(self, key):
        d = self.__dict__
        if "_a" not in d and type(key) is int:
            vals = d["_vals"]
            if -len(vals) <= key < len(vals):
                return vals[key]
        return ndarray.__getitem__(self, key)

    def __len__(self):
        d = self.__dict__
        return len(d["_vals"]) if "_a" not in d else ndarray.__len__(self)


# ---- creation ------------------------------------------------------------------------------

def array(obj, dtype=None, copy=True):
    """Array from a scalar, a nested sequence or another array."""
    c = _core(obj)
    dt = _dtype_name(dtype)
    if dt and dt != c.dtype():
        c = c.astype(dt)
    elif isinstance(obj, ndarray) and copy:
        c = c.copy()
    return _wrap_array(c)


def asarray(obj, dtype=None):
    if isinstance(obj, ndarray) and (dtype is None or _dtype_name(dtype) == obj._a.dtype()):
        return obj
    return array(obj, dtype)


asanyarray = asarray


def zeros(shape, dtype=float):
    return _wrap_array(_pyw.full(_shape_arg(shape), 0.0, _dtype_name(dtype)))


def ones(shape, dtype=float):
    return _wrap_array(_pyw.full(_shape_arg(shape), 1.0, _dtype_name(dtype)))


empty = zeros


def full(shape, fill_value, dtype=None):
    dt = _dtype_name(dtype) or _scalar_dtype(fill_value)
    return _wrap_array(_pyw.full(_shape_arg(shape), float(fill_value), dt))


def zeros_like(a, dtype=None):
    a = asarray(a)
    return zeros(a.shape, dtype or a.dtype)


def ones_like(a, dtype=None):
    a = asarray(a)
    return ones(a.shape, dtype or a.dtype)


empty_like = zeros_like


def full_like(a, fill_value, dtype=None):
    a = asarray(a)
    return full(a.shape, fill_value, dtype or a.dtype)


def arange(start, stop=None, step=1, dtype=None):
    if stop is None:
        start, stop = 0, start
    dt = _dtype_name(dtype)
    if dt is None:
        dt = "int64" if _bi.all(isinstance(v, _numbers.Integral) for v in (start, stop, step)) else "float64"
    return _wrap_array(_pyw.arange(float(start), float(stop), float(step), dt))


def linspace(start, stop, num=50, endpoint=True, retstep=False, dtype=None):
    r = _wrap_array(_pyw.linspace(float(start), float(stop), int(num), endpoint))
    if dtype is not None:
        r = r.astype(dtype)
    if retstep:
        div = (num - 1) if endpoint else num
        return r, (stop - start) / div if div > 0 else nan
    return r


def logspace(start, stop, num=50, base=10.0):
    return _wrap_array(_pyw.logspace(float(start), float(stop), int(num), float(base)))


def eye(N, M=None, k=0, dtype=float):
    return _wrap_array(_pyw.eye(int(N), int(N if M is None else M), int(k))).astype(dtype)


def identity(n, dtype=float):
    return eye(n, dtype=dtype)


def diag(v, k=0):
    v = asarray(v)
    if v.ndim == 1:
        n = v.size + abs(k)
        out = zeros((n, n), v.dtype)
        for i, x in enumerate(v):
            r, c = (i, i + k) if k >= 0 else (i - k, i)
            out[r, c] = x
        return out
    if v.ndim == 2:
        if k == 0:
            return v.diagonal()
        rows, cols = v.shape
        return array([v[i, i + k] if k >= 0 else v[i - k, i]
                      for i in range(min(rows, cols - k) if k >= 0 else min(rows + k, cols))])
    raise ValueError("Input must be 1- or 2-d.")


def copy(a):
    return array(a, copy=True)


# ---- shape ------------------------------------------------------------------------------------

def shape(a):
    return asarray(a).shape


def ndim(a):
    return asarray(a).ndim


def size(a):
    return asarray(a).size


def reshape(a, newshape):
    return asarray(a).reshape(newshape)


def ravel(a):
    return asarray(a).ravel()


def transpose(a, axes=None):
    a = asarray(a)
    return a.transpose() if axes is None else a.transpose(axes)


def squeeze(a):
    return asarray(a).squeeze()


def expand_dims(a, axis):
    return _wrap_array(asarray(a)._a.expand_dims(axis))


def atleast_1d(a):
    a = asarray(a)
    return a.reshape(1) if a.ndim == 0 else a


def atleast_2d(a):
    a = asarray(a)
    if a.ndim == 0:
        return a.reshape(1, 1)
    return a.reshape(1, -1) if a.ndim == 1 else a


def concatenate(arrays, axis=0):
    if axis is None:
        return _wrap_array(_pyw.concatenate([_core(a).flatten() for a in arrays], 0))
    return _wrap_array(_pyw.concatenate([_core(a) for a in arrays], axis))


def stack(arrays, axis=0):
    return _wrap_array(_pyw.stack([_core(a) for a in arrays], axis))


def vstack(arrays):
    return concatenate([atleast_2d(a) for a in arrays], 0)


def hstack(arrays):
    arrs = [atleast_1d(a) for a in arrays]
    return concatenate(arrs, 0 if arrs[0].ndim == 1 else 1)


def column_stack(arrays):
    cols = [asarray(a) for a in arrays]
    return concatenate([c.reshape(-1, 1) if c.ndim == 1 else c for c in cols], 1)


row_stack = vstack


def tile(a, reps):
    a = asarray(a)
    if isinstance(reps, _numbers.Integral):
        reps = (reps,)
    out = a
    if len(reps) > out.ndim:
        out = out.reshape((1,) * (len(reps) - out.ndim) + out.shape)
    reps = (1,) * (out.ndim - len(reps)) + tuple(reps)
    for ax, r in enumerate(reps):
        if r != 1:
            out = concatenate([out] * r, ax)
    return out


def repeat(a, repeats, axis=None):
    a = asarray(a)
    if axis is None:
        a = a.ravel()
        axis = 0
    n = a.shape[axis]
    idx = [i for i in range(n) for _ in range(repeats)]
    return _wrap_array(a._a.take(idx, axis))


def flip(a, axis=None):
    a = asarray(a)
    if axis is None:
        return a.ravel()[::-1].reshape(a.shape)
    key = [slice(None)] * a.ndim
    key[axis] = slice(None, None, -1)
    return a[tuple(key)]


def flipud(a):
    return flip(a, 0)


def fliplr(a):
    return flip(a, 1)


def roll(a, shift, axis=None):
    a = asarray(a)
    if axis is None:
        flat = a.ravel()
        n = flat.size
        idx = [(i - shift) % n for i in range(n)]
        return _wrap_array(flat._a.take(idx, 0)).reshape(a.shape)
    n = a.shape[axis]
    idx = [(i - shift) % n for i in range(n)]
    return _wrap_array(a._a.take(idx, axis))


def meshgrid(x, y, indexing="xy"):
    X, Y = _pyw.meshgrid(_core(x).flatten(), _core(y).flatten())
    X, Y = _wrap_array(X), _wrap_array(Y)
    if indexing == "ij":
        return X.T, Y.T
    return X, Y


def broadcast_to(a, shape):
    return _wrap_array(_core(a).broadcast_to(_shape_arg(shape)))


# ---- element-wise functions ---------------------------------------------------------------------

def _unary(name):
    def f(x, out=None):
        r = _wrap(_core(x).apply(name))
        return r
    f.__name__ = name
    f.__doc__ = f"Element-wise {name} (C++ pyw::NDArray::apply)."
    return f


for _n in ("sqrt", "square", "exp", "expm1", "log", "log1p", "log2", "log10", "sin", "cos", "tan",
           "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh",
           "floor", "ceil", "trunc", "rint", "sign", "isnan", "isinf", "isfinite", "deg2rad",
           "rad2deg", "reciprocal", "negative"):
    globals()[_n] = _unary(_n)
absolute = abs = _unary("abs")
fabs = absolute
radians = deg2rad  # noqa: F821
degrees = rad2deg  # noqa: F821
fix = trunc  # noqa: F821


def _binary(name):
    def f(x1, x2):
        return _wrap(getattr(_core(x1), name)(_core(x2)))
    f.__name__ = name
    return f


add = _binary("add")
subtract = _binary("sub")
multiply = _binary("mul")
divide = true_divide = _binary("div")
floor_divide = _binary("floordiv")
mod = remainder = _binary("mod")
power = _binary("pow")
maximum = fmax = _binary("maximum")
minimum = fmin = _binary("minimum")
arctan2 = _binary("arctan2")
hypot = _binary("hypot")
less = _binary("lt")
less_equal = _binary("le")
greater = _binary("gt")
greater_equal = _binary("ge")
equal = _binary("eq")
not_equal = _binary("ne")
logical_and = _binary("logical_and")
logical_or = _binary("logical_or")
logical_xor = _binary("logical_xor")


def logical_not(x):
    return _wrap(_core(x).logical_not())


def around(a, decimals=0):
    return _wrap(_core(a).round(decimals))


round_ = around


def round(a, decimals=0):  # noqa: A001 - numpy name
    return around(a, decimals)


def clip(a, a_min, a_max):
    return _wrap(_core(a).clip(-inf if a_min is None else float(a_min), inf if a_max is None else float(a_max)))


def where(condition, x=None, y=None):
    if x is None and y is None:
        return nonzero(condition)
    return _wrap(_pyw.where(_core(condition), _core(x), _core(y)))


def nonzero(a):
    a = asarray(a)
    flat = [i for i, v in enumerate(a._a.data()) if v != 0]
    if a.ndim <= 1:
        return (array(flat, dtype=int),)
    out = [[] for _ in a.shape]
    for f in flat:
        for d in range(a.ndim - 1, -1, -1):
            out[d].append(f % a.shape[d])
            f //= a.shape[d]
    return tuple(array(o, dtype=int) for o in out)


def argwhere(a):
    return array(list(zip(*[list(i) for i in nonzero(a)])), dtype=int).reshape(-1, asarray(a).ndim)


def nan_to_num(x, nan=0.0, posinf=1.7976931348623157e308, neginf=-1.7976931348623157e308):
    x = asarray(x, float)
    out = where(isnan(x), nan, x)  # noqa: F821
    out = where(isinf(out) & (out > 0), posinf, out)  # noqa: F821
    return where(isinf(out) & (out < 0), neginf, out)  # noqa: F821


def isclose(a, b, rtol=1e-05, atol=1e-08):
    return _wrap(_core(a).isclose(_core(b), rtol, atol))


def allclose(a, b, rtol=1e-05, atol=1e-08):
    return _bi.bool(_core(a).isclose(_core(b), rtol, atol).all())


def array_equal(a, b):
    a, b = asarray(a), asarray(b)
    return a.shape == b.shape and _bi.bool((a == b).all()) if a.size else a.shape == b.shape


# ---- reductions ------------------------------------------------------------------------------------

def sum(a, axis=None, keepdims=False):  # noqa: A001
    return asarray(a).sum(axis, keepdims)


def prod(a, axis=None):
    return asarray(a).prod(axis)


def mean(a, axis=None, keepdims=False):
    return asarray(a).mean(axis, keepdims)


average = mean


def std(a, axis=None, ddof=0):
    return asarray(a).std(axis, ddof)


def var(a, axis=None, ddof=0):
    return asarray(a).var(axis, ddof)


def min(a, axis=None):  # noqa: A001
    return asarray(a).min(axis)


def max(a, axis=None):  # noqa: A001
    return asarray(a).max(axis)


amin = min
amax = max


def ptp(a, axis=None):
    return asarray(a).ptp(axis)


def argmin(a, axis=None):
    return asarray(a).argmin(axis)


def argmax(a, axis=None):
    return asarray(a).argmax(axis)


def any(a, axis=None):  # noqa: A001
    return asarray(a).any(axis)


def all(a, axis=None):  # noqa: A001
    return asarray(a).all(axis)


def median(a, axis=None):
    return asarray(a)._reduce("median", axis)


def count_nonzero(a, axis=None):
    m = asarray(a) != 0
    return int(m.sum()) if axis is None else m.sum(axis)


def _nan_reduce(fn):
    def f(a, axis=None):
        a = asarray(a, float)
        if axis is not None:
            raise NotImplementedError("nan-reductions along an axis are not supported")
        return fn(a[~isnan(a)])  # noqa: F821
    return f


nansum = _nan_reduce(lambda v: v.sum())
nanmean = _nan_reduce(lambda v: v.mean())
nanmin = _nan_reduce(lambda v: v.min())
nanmax = _nan_reduce(lambda v: v.max())
nanstd = _nan_reduce(lambda v: v.std())


def cumsum(a, axis=None):
    return asarray(a).cumsum(axis)


def cumprod(a, axis=None):
    return asarray(a).cumprod(axis)


def diff(a, n=1, axis=-1):
    return _wrap_array(_core(a).diff(n, axis))


def sort(a, axis=-1):
    a = asarray(a)
    if axis is None:
        return _wrap_array(a._a.flatten().sort(0))
    return _wrap_array(a._a.sort(axis))


def argsort(a, axis=-1):
    return asarray(a).argsort(axis)


def percentile(a, q, axis=None):
    if axis is not None:
        raise NotImplementedError("percentile along an axis is not supported")
    v = sort(asarray(a, float).ravel(), 0).tolist()
    if not v:
        return nan

    def one(p):
        pos = (len(v) - 1) * p / 100.0
        lo = int(_math.floor(pos))
        hi = _bi.min(lo + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (pos - lo)

    if isinstance(q, (_numbers.Number,)):
        return one(q)
    return array([one(p) for p in q])


def quantile(a, q, axis=None):
    if isinstance(q, _numbers.Number):
        return percentile(a, q * 100, axis)
    return percentile(a, [x * 100 for x in q], axis)


def cov(m, y=None, ddof=1):
    X = atleast_2d(asarray(m, float))
    if y is not None:
        X = vstack([X, atleast_2d(asarray(y, float))])
    Xc = X - X.mean(axis=1, keepdims=True)
    c = Xc.dot(Xc.T) / (X.shape[1] - ddof)
    return c.item() if c.size == 1 else c


def corrcoef(x, y=None):
    c = asarray(cov(x, y))
    d = sqrt(c.diagonal())  # noqa: F821
    return c / outer(d, d)


# ---- linear algebra & numerics -----------------------------------------------------------------------

def dot(a, b):
    return _wrap(_core(a).dot(_core(b)))


matmul = dot


def inner(a, b):
    return _wrap(_core(a).flatten().dot(_core(b).flatten()))


vdot = inner


def outer(a, b):
    return _wrap_array(_pyw.outer(_core(a).flatten(), _core(b).flatten()))


def cross(a, b):
    a, b = asarray(a, float).tolist(), asarray(b, float).tolist()
    if len(a) == 2:
        return a[0] * b[1] - a[1] * b[0]
    return array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def trace(a):
    return asarray(a).trace()


def interp(x, xp, fp):
    r = _pyw.interp(_core(x), _core(xp), _core(fp))
    return _wrap(r) if r.ndim() else r.item(0)


def histogram(a, bins=10, range=None, density=False):  # noqa: A002
    a = asarray(a, float).ravel()
    if not isinstance(bins, _numbers.Integral):
        edges = asarray(bins, float)
        counts = [0] * (edges.size - 1)
        e = edges.tolist()
        for v in a.tolist():
            for i in builtins_range(len(e) - 1):
                if e[i] <= v < e[i + 1] or (i == len(e) - 2 and v == e[-1]):
                    counts[i] += 1
                    break
        counts = array(counts)
    else:
        lo, hi = (a.min(), a.max()) if range is None else range
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        counts = _wrap_array(_pyw.histogram_counts(a._a, int(bins), float(lo), float(hi)))
        edges = linspace(lo, hi, int(bins) + 1)
    if density:
        widths = diff(edges)
        counts = counts / (counts.sum() * widths)
    return counts, edges


builtins_range = _bi.range


def polyfit(x, y, deg):
    return _wrap_array(_pyw.polyfit(_core(x), _core(y), int(deg)))


def polyval(p, x):
    pc, xc = _core(p), _core(x)
    r = _pyw.polyval(pc, xc)
    if pc.dtype() != "float64" and xc.dtype() != "float64":
        r = r.astype("int64")
    return _wrap(r) if r.ndim() else _scalar(r.item(0), r.dtype())


class poly1d:
    """Polynomial with coefficients highest degree first."""

    def __init__(self, coeffs):
        self.coeffs = asarray(coeffs, float)

    def __call__(self, x):
        return polyval(self.coeffs, x)

    @property
    def order(self):
        return self.coeffs.size - 1

    def __repr__(self):
        return f"poly1d({self.coeffs.tolist()})"


def unique(a, return_counts=False):
    u = _wrap_array(_pyw.unique(_core(a)))
    if return_counts:
        flat = asarray(a).ravel().tolist()
        return u, array([flat.count(v) for v in u.tolist()])
    return u


def convolve(a, v, mode="full"):
    full_ = _wrap_array(_pyw.convolve(_core(a).flatten(), _core(v).flatten()))
    n, m = asarray(a).size, asarray(v).size
    if mode == "full":
        return full_
    if mode == "same":
        start = (m - 1) // 2
        return full_[start:start + _bi.max(n, m)]
    if mode == "valid":
        return full_[_bi.min(n, m) - 1:_bi.max(n, m)]
    raise ValueError("mode must be 'full', 'same' or 'valid'")


def trapezoid(y, x=None, dx=1.0):
    y = asarray(y, float)
    if x is None:
        x = arange(y.size) * dx
    return _pyw.trapezoid(y._a, asarray(x, float)._a)


trapz = trapezoid


def gradient(f, dx=1.0):
    f = asarray(f, float)
    v = f.tolist()
    n = len(v)
    if n < 2:
        raise ValueError("gradient requires at least 2 points")
    g = [0.0] * n
    g[0] = (v[1] - v[0]) / dx
    g[-1] = (v[-1] - v[-2]) / dx
    for i in builtins_range(1, n - 1):
        g[i] = (v[i + 1] - v[i - 1]) / (2 * dx)
    return array(g)


from . import linalg, random  # noqa: E402,F401

__all__ = [n for n in dir() if not n.startswith("_")]
