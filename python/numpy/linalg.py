"""numpy.linalg on the C++ pyw core."""

import _pyw

from . import _core, _wrap_array, asarray


class LinAlgError(ValueError):
    pass


def solve(a, b):
    try:
        return _wrap_array(_pyw.solve(_core(a).astype("float64"), _core(b).astype("float64")))
    except RuntimeError as exc:
        raise LinAlgError(str(exc)) from None


def inv(a):
    try:
        return _wrap_array(_pyw.inv(_core(a).astype("float64")))
    except RuntimeError as exc:
        raise LinAlgError(str(exc)) from None


def det(a):
    return _pyw.det(_core(a))


def norm(x, ord=None, axis=None):
    x = asarray(x, float)
    if axis is not None:
        return (x * x).sum(axis) ** 0.5
    if ord is None or ord == 2 and x.ndim == 1 or ord == "fro":
        return _pyw.norm(x._a)
    if ord == 1 and x.ndim == 1:
        return float(abs(x).sum())
    if ord == float("inf") and x.ndim == 1:
        return float(abs(x).max())
    raise NotImplementedError(f"norm(ord={ord!r}) is not supported")


def eigvalsh(a):
    return _wrap_array(_pyw.eigvalsh(_core(a).astype("float64")))


def matrix_power(a, n):
    a = asarray(a, float)
    if n < 0:
        a, n = inv(a), -n
    result = _wrap_array(_pyw.eye(a.shape[0], a.shape[0], 0))
    while n:
        if n & 1:
            result = result @ a
        a = a @ a
        n >>= 1
    return result


def lstsq(a, b, rcond=None):
    a, b = asarray(a, float), asarray(b, float)
    x = solve(a.T @ a, a.T @ b)
    r = b - a @ x
    residuals = asarray((r * r).sum(0) if r.ndim > 1 else [(r * r).sum()])
    return x, residuals, a.shape[1], None
