"""numpy.random on the C++ pyw::Random generator (64-bit Mersenne Twister)."""

import numbers as _numbers
import time as _time

import _pyw

from . import _core, _wrap, _wrap_array, asarray


def _shape(size):
    if size is None:
        return []
    if isinstance(size, _numbers.Integral):
        return [int(size)]
    return [int(s) for s in size]


def _out(c, size):
    return _wrap(c) if size is None else _wrap_array(c)


class Generator:
    """Random generator (numpy.random.Generator subset)."""

    def __init__(self, seed=None):
        self._r = _pyw.Random(_time.time_ns() & 0xFFFFFFFFFFFF if seed is None else int(seed))

    def random(self, size=None):
        return _out(self._r.rand(_shape(size)), size)

    def standard_normal(self, size=None):
        return _out(self._r.randn(_shape(size)), size)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return _out(self._r.normal(float(loc), float(scale), _shape(size)), size)

    def uniform(self, low=0.0, high=1.0, size=None):
        return _out(self._r.uniform(float(low), float(high), _shape(size)), size)

    def integers(self, low, high=None, size=None):
        if high is None:
            low, high = 0, low
        return _out(self._r.integers(int(low), int(high), _shape(size)), size)

    def exponential(self, scale=1.0, size=None):
        return _out(self._r.exponential(float(scale), _shape(size)), size)

    def poisson(self, lam=1.0, size=None):
        return _out(self._r.poisson(float(lam), _shape(size)), size)

    def permutation(self, x):
        if isinstance(x, _numbers.Integral):
            return _wrap_array(self._r.permutation(int(x)))
        a = asarray(x)
        return a[_wrap_array(self._r.permutation(len(a)))]

    def shuffle(self, x):
        perm = self.permutation(len(x))
        shuffled = [x[int(i)] for i in perm]
        for i, v in enumerate(shuffled):
            x[i] = v

    def choice(self, a, size=None, replace=True, p=None):
        if p is not None:
            raise NotImplementedError("choice(p=...) is not supported")
        pool = _wrap_array(_pyw.arange(0.0, float(a), 1.0, "int64")) if isinstance(a, _numbers.Integral) else asarray(a)
        n = 1 if size is None else int(size) if isinstance(size, _numbers.Integral) else _prod(size)
        c = self._r.choice(_core(pool).flatten(), n, replace)
        if size is None:
            return _wrap(c.reshape([]))
        return _wrap_array(c.reshape(_shape(size)))


def _prod(shape):
    n = 1
    for s in shape:
        n *= int(s)
    return n


def default_rng(seed=None):
    return Generator(seed)


_global = Generator()


def seed(s=None):
    _global._r.seed(_time.time_ns() & 0xFFFFFFFFFFFF if s is None else int(s))


def rand(*shape):
    return _global.random(shape if shape else None)


def randn(*shape):
    return _global.standard_normal(shape if shape else None)


def random(size=None):
    return _global.random(size)


random_sample = random


def normal(loc=0.0, scale=1.0, size=None):
    return _global.normal(loc, scale, size)


def standard_normal(size=None):
    return _global.standard_normal(size)


def uniform(low=0.0, high=1.0, size=None):
    return _global.uniform(low, high, size)


def randint(low, high=None, size=None):
    return _global.integers(low, high, size)


def exponential(scale=1.0, size=None):
    return _global.exponential(scale, size)


def poisson(lam=1.0, size=None):
    return _global.poisson(lam, size)


def permutation(x):
    return _global.permutation(x)


def shuffle(x):
    _global.shuffle(x)


def choice(a, size=None, replace=True, p=None):
    return _global.choice(a, size, replace, p)
