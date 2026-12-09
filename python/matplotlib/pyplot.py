"""matplotlib.pyplot state machine over the C++ pyw::Figure / pyw::Axes."""

import math as _math
import numbers as _numbers

import _pyw

from . import rcParams

_NaN = float("nan")


# ---- argument helpers ----------------------------------------------------------------------

def _floats(v):
    """Flat list of floats from a scalar, sequence or numpy array."""
    if v is None:
        return []
    if hasattr(v, "_a"):  # our numpy.ndarray
        return list(v._a.data())
    if isinstance(v, (_numbers.Number,)):
        return [float(v)]
    out = []
    for x in v:
        if hasattr(x, "_a") or (not isinstance(x, (str, bytes)) and hasattr(x, "__iter__")):
            out.extend(_floats(x))
        else:
            out.append(float(x))
    return out


def _grid(v):
    """(row-major values, rows, cols) of a 2-D array-like."""
    if hasattr(v, "_a"):
        shape = v._a.shape()
        if len(shape) != 2:
            raise TypeError(f"Invalid shape {tuple(shape)} for image data (expected 2-D)")
        return list(v._a.data()), shape[0], shape[1]
    rows = [list(r) for r in v]
    return [float(x) for r in rows for x in r], len(rows), len(rows[0]) if rows else 0


def _num(v):
    return _NaN if v is None else float(v)


def _str(v):
    return "" if v is None else str(v)


def _color(v):
    if v is None:
        return ""
    if isinstance(v, (tuple, list)) and len(v) in (3, 4) and all(isinstance(c, _numbers.Number) for c in v):
        return "#" + "".join(f"{max(0, min(255, round(c * 255))):02x}" for c in v)
    return str(v)


def _colors(v):
    if v is None:
        return []
    if isinstance(v, str) or (isinstance(v, (tuple, list)) and len(v) in (3, 4)
                              and all(isinstance(c, _numbers.Number) for c in v)):
        return [_color(v)]
    return [_color(c) for c in v]


def _pick(kw, *names, default=None):
    for n in names:
        if n in kw:
            return kw.pop(n)
    return default


def _is_categorical(x):
    return not hasattr(x, "_a") and not isinstance(x, (str, _numbers.Number)) and any(isinstance(v, str) for v in x)


# ---- artists handed back to scripts ------------------------------------------------------------

class Artist:
    def __init__(self, axes, kind):
        self.axes = axes
        self.kind = kind

    def set_label(self, label):
        pass


class Line2D(Artist):
    def __init__(self, axes):
        super().__init__(axes, "line")

    def __repr__(self):
        return "<Line2D>"


class ScalarMappable(Artist):
    """Color-mapped artist (image, contour, contourf, scatter with c=) usable by colorbar()."""


class BarContainer(list):
    pass


# ---- Axes ------------------------------------------------------------------------------------------

class Axes:
    """Wrapper of pyw::Axes taking matplotlib keyword arguments."""

    def __init__(self, figure, core):
        self.figure = figure
        self._ax = core
        self._xticks = None
        self._yticks = None

    # -- artists
    def plot(self, *args, **kw):
        groups = []
        args = list(args)
        while args:
            if len(args) == 1 or isinstance(args[1], str):
                y = args.pop(0)
                x = None
            else:
                x, y = args.pop(0), args.pop(0)
            fmt = args.pop(0) if args and isinstance(args[0], str) else ""
            groups.append((x, y, fmt))
        color = _color(_pick(kw, "color", "c"))
        label = _str(kw.pop("label", None))
        lw = _num(_pick(kw, "linewidth", "lw"))
        ls = _str(_pick(kw, "linestyle", "ls"))
        marker = _str(kw.pop("marker", None))
        ms = _num(_pick(kw, "markersize", "ms"))
        alpha = _num(kw.pop("alpha", None))
        _ignore(kw, "zorder", "markerfacecolor", "mfc", "markeredgecolor", "mec", "solid_capstyle", "drawstyle")
        lines = []
        for x, y, fmt in groups:
            ys = _floats(y)
            if hasattr(y, "_a") and len(y._a.shape()) == 2:
                cols = y._a.shape()[1]
                xs_all = _floats(x) if x is not None else [float(i) for i in range(y._a.shape()[0])]
                for c in range(cols):
                    self._ax.plot(xs_all, ys[c::cols], fmt, color, label if c == 0 else "", lw, ls, marker, ms, alpha)
                    lines.append(Line2D(self))
                continue
            xs = _floats(x) if x is not None else [float(i) for i in range(len(ys))]
            self._ax.plot(xs, ys, fmt, color, label, lw, ls, marker, ms, alpha)
            lines.append(Line2D(self))
        return lines

    def scatter(self, x, y, s=None, c=None, marker=None, cmap=None, vmin=None, vmax=None, alpha=None,
                label=None, edgecolors=None, edgecolor=None, color=None, **kw):
        _ignore(kw, "zorder", "linewidths")
        values, colors = [], []
        c = color if c is None else c
        if c is not None:
            if isinstance(c, str) or (isinstance(c, (tuple, list)) and c and isinstance(c[0], str)):
                colors = _colors(c)
            elif isinstance(c, (tuple, list)) and len(c) in (3, 4) and all(isinstance(v, _numbers.Number) for v in c) \
                    and len(_floats(x)) not in (3, 4):
                colors = _colors(c)
            else:
                values = _floats(c)
        self._ax.scatter(_floats(x), _floats(y), _floats(s), colors, values, _str(cmap), _num(vmin), _num(vmax),
                         _str(marker), _str(label), _num(alpha), _color(edgecolors or edgecolor))
        return ScalarMappable(self, "scatter")

    def _bar(self, x, height, width, bottom, color, label, edgecolor, alpha, horizontal):
        labels = None
        if _is_categorical(x):
            labels = [str(v) for v in x]
            x = list(range(len(labels)))
        xs = _floats(x)
        hs = _floats(height)
        if len(hs) == 1 and len(xs) > 1:
            hs = hs * len(xs)
        self._ax.bar(xs, hs, _num(width), _floats(bottom), _colors(color), _str(label), _color(edgecolor),
                     _num(alpha), horizontal)
        if labels is not None:
            (self.set_yticks if horizontal else self.set_xticks)(xs, labels)
        return BarContainer(Artist(self, "bar") for _ in xs)

    def bar(self, x, height, width=0.8, bottom=None, color=None, label=None, edgecolor=None, alpha=None,
            align="center", **kw):
        _ignore(kw, "zorder", "linewidth", "tick_label", "hatch")
        return self._bar(x, height, width, bottom, color, label, edgecolor, alpha, False)

    def barh(self, y, width, height=0.8, left=None, color=None, label=None, edgecolor=None, alpha=None, **kw):
        _ignore(kw, "zorder", "linewidth", "align")
        return self._bar(y, width, height, left, color, label, edgecolor, alpha, True)

    def hist(self, x, bins=10, range=None, density=False, color=None, label=None, alpha=None, edgecolor=None,
             histtype="bar", **kw):
        _ignore(kw, "zorder", "linewidth", "rwidth")
        import numpy as np
        lo, hi = (None, None) if range is None else range
        if not isinstance(bins, _numbers.Integral):
            edges = _floats(bins)
            counts, _ = np.histogram(x, edges, density=density)
            centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
            widths = [b - a for a, b in zip(edges[:-1], edges[1:])]
            for i, (cx, w) in enumerate(zip(centers, widths)):
                self._ax.bar([cx], [counts.tolist()[i]], w, [], _colors(color) or ["C0"],
                             _str(label) if i == 0 else "", _color(edgecolor), _num(alpha), False)
            return counts, np.array(edges), BarContainer()
        counts = self._ax.hist(_floats(x), int(bins), _num(lo), _num(hi), density, _color(color), _str(label),
                               _num(alpha), _color(edgecolor), histtype)
        data = _floats(x)
        lo = min(data) if lo is None else lo
        hi = max(data) if hi is None else hi
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        return np.array(counts), np.linspace(lo, hi, int(bins) + 1), BarContainer()

    def fill_between(self, x, y1, y2=0, color=None, alpha=None, label=None, **kw):
        _ignore(kw, "zorder", "linewidth", "edgecolor", "where", "interpolate", "facecolor")
        self._ax.fill_between(_floats(x), _floats(y1), _floats(y2), _color(color), _num(alpha), _str(label))
        return Artist(self, "fill")

    def errorbar(self, x, y, yerr=None, xerr=None, fmt="", color=None, label=None, capsize=None, **kw):
        _ignore(kw, "zorder", "ecolor", "elinewidth", "linewidth", "lw", "markersize", "ms", "alpha")
        self._ax.errorbar(_floats(x), _floats(y), _floats(yerr), _floats(xerr), fmt, _color(color), _str(label),
                          _num(capsize))
        return Artist(self, "errorbar")

    def axhline(self, y=0, color=None, linestyle=None, linewidth=None, ls=None, lw=None, **kw):
        _ignore(kw, "zorder", "alpha", "label", "xmin", "xmax")
        self._ax.axhline(float(y), _color(color) or "k", _str(linestyle or ls), _num(linewidth or lw))

    def axvline(self, x=0, color=None, linestyle=None, linewidth=None, ls=None, lw=None, **kw):
        _ignore(kw, "zorder", "alpha", "label", "ymin", "ymax")
        self._ax.axvline(float(x), _color(color) or "k", _str(linestyle or ls), _num(linewidth or lw))

    def imshow(self, X, cmap=None, vmin=None, vmax=None, extent=None, origin=None, aspect=None,
               interpolation=None, **kw):
        _ignore(kw, "alpha", "zorder")
        data, rows, cols = _grid(X)
        self._ax.imshow(data, rows, cols, _str(cmap), _num(vmin), _num(vmax), _floats(extent), _str(origin),
                        _str(aspect))
        return ScalarMappable(self, "image")

    def contourf(self, *args, levels=None, cmap=None, **kw):
        _ignore(kw, "alpha", "zorder", "extend")
        xs, ys, data, levels = _contour_args(args, levels)
        n = 7 if levels is None else (levels if isinstance(levels, _numbers.Integral) else len(levels) - 1)
        self._ax.contourf(xs, ys, data, int(n), _str(cmap))
        return ScalarMappable(self, "contourf")

    def contour(self, *args, levels=None, colors=None, cmap=None, linewidths=None, linestyles=None, **kw):
        """Contour lines: contour([X, Y,] Z, [levels], ...), levels a count or the values."""
        _ignore(kw, "alpha", "zorder", "extend", "origin", "antialiased")
        xs, ys, data, levels = _contour_args(args, levels)
        if levels is None or isinstance(levels, _numbers.Integral):
            values, n = [], 7 if levels is None else int(levels)
        else:
            values = _floats(levels)
            n = len(values)
        widths = [] if linewidths is None else _floats(linewidths)
        style = linestyles if linestyles is None or isinstance(linestyles, str) else list(linestyles)[0]
        self._ax.contour(xs, ys, data, values, n, _str(cmap), _colors(colors), widths, _str(style))
        return ScalarMappable(self, "contour")

    def pie(self, x, labels=None, colors=None, autopct=None, startangle=0, **kw):
        _ignore(kw, "shadow", "explode", "wedgeprops", "textprops", "counterclock", "radius")
        vals = _floats(x)
        total = sum(vals) or 1.0
        pct = []
        if autopct:
            for v in vals:
                p = 100.0 * v / total
                pct.append(autopct(p) if callable(autopct) else autopct % p)
        self._ax.pie(vals, [str(lb) for lb in (labels or [])], _colors(colors), pct, float(startangle))
        return [Artist(self, "wedge") for _ in vals]

    def text(self, x, y, s, color=None, fontsize=None, ha=None, va=None, horizontalalignment=None,
             verticalalignment=None, **kw):
        _ignore(kw, "transform", "fontweight", "weight", "bbox", "rotation", "zorder", "alpha")
        self._ax.text(float(x), float(y), str(s), _color(color), _num(fontsize), _str(ha or horizontalalignment),
                      _str(va or verticalalignment))

    def annotate(self, text, xy, xytext=None, **kw):
        x, y = xytext if xytext is not None else xy
        self.text(x, y, text, color=kw.get("color"), fontsize=kw.get("fontsize"))

    # -- decoration
    def set_title(self, t, **kw):
        self._ax.set_title(str(t))

    def set_xlabel(self, t, **kw):
        self._ax.set_xlabel(str(t))

    def set_ylabel(self, t, **kw):
        self._ax.set_ylabel(str(t))

    def set_xlim(self, left=None, right=None):
        if isinstance(left, (tuple, list)):
            left, right = left
        self._ax.set_xlim(_num(left), _num(right))

    def set_ylim(self, bottom=None, top=None):
        if isinstance(bottom, (tuple, list)):
            bottom, top = bottom
        self._ax.set_ylim(_num(bottom), _num(top))

    def get_xlim(self):
        return tuple(self._ax.get_xlim())

    def get_ylim(self):
        return tuple(self._ax.get_ylim())

    def set_xscale(self, s):
        self._ax.set_xscale(s)

    def set_yscale(self, s):
        self._ax.set_yscale(s)

    def set_xticks(self, ticks, labels=None):
        self._xticks = _floats(ticks)
        self._ax.set_xticks(self._xticks, [str(v) for v in labels] if labels is not None else [])

    def set_yticks(self, ticks, labels=None):
        self._yticks = _floats(ticks)
        self._ax.set_yticks(self._yticks, [str(v) for v in labels] if labels is not None else [])

    def set_xticklabels(self, labels, **kw):
        if self._xticks is None:
            self.set_xticks(list(range(len(labels))))
        self._ax.set_xticks(self._xticks, [str(v) for v in labels])

    def set_yticklabels(self, labels, **kw):
        if self._yticks is None:
            self.set_yticks(list(range(len(labels))))
        self._ax.set_yticks(self._yticks, [str(v) for v in labels])

    def grid(self, visible=True, **kw):
        self._ax.grid(bool(visible) if visible is not None else True)

    def legend(self, *args, loc="best", **kw):
        _ignore(kw, "fontsize", "frameon", "ncol", "title", "framealpha", "bbox_to_anchor")
        self._ax.legend(str(loc))

    def set_aspect(self, aspect, **kw):
        self._ax.set_aspect("equal" if aspect in ("equal", 1, 1.0) else "auto")

    def axis(self, arg=None):
        if arg in ("off", False):
            self._ax.set_axis_on(False)
        elif arg in ("on", True):
            self._ax.set_axis_on(True)
        elif arg in ("equal", "scaled", "image"):
            self._ax.set_aspect("equal")
        elif isinstance(arg, (tuple, list)) and len(arg) == 4:
            self.set_xlim(arg[0], arg[1])
            self.set_ylim(arg[2], arg[3])
        return self.get_xlim() + self.get_ylim()

    def set_axis_off(self):
        self._ax.set_axis_on(False)

    def set(self, **kw):
        for k, v in kw.items():
            fn = getattr(self, "set_" + k, None)
            if fn is None:
                raise AttributeError(f"Axes.set() got an unexpected keyword argument '{k}'")
            fn(*v) if k in ("xlim", "ylim") and isinstance(v, (tuple, list)) else fn(v)

    def cla(self):
        self._ax.cla()

    clear = cla


def _row_or_axis(v, n, axis):
    if v is None:
        return [float(i) for i in range(n)]
    if hasattr(v, "_a") and len(v._a.shape()) == 2:
        shape = v._a.shape()
        data = v._a.data()
        return data[:shape[1]] if axis == 1 else data[::shape[1]]
    return _floats(v)


def _contour_args(args, levels):
    """(x per column, y per row, row-major Z, levels) of contour([X, Y,] Z, [levels])."""
    if len(args) >= 3:
        X, Y, Z = args[:3]
        if len(args) > 3:
            levels = args[3]
    else:
        Z = args[0]
        X = Y = None
        if len(args) > 1:
            levels = args[1]
    data, rows, cols = _grid(Z)
    return _row_or_axis(X, cols, axis=1), _row_or_axis(Y, rows, axis=0), data, levels


def _ignore(kw, *names):
    for n in names:
        kw.pop(n, None)
    if kw:
        raise TypeError(f"unsupported keyword argument(s): {', '.join(sorted(kw))}")


# ---- Figure ------------------------------------------------------------------------------------------

class _AxesGrid(list):
    """2-D array of Axes returned by subplots(); supports a[i, j], a[i][j], a.flat and a.ravel()."""

    def __init__(self, rows):
        super().__init__(rows)
        self.shape = (len(rows), len(rows[0]) if rows and isinstance(rows[0], list) else 1)

    def __getitem__(self, k):
        if isinstance(k, tuple):
            r, c = k
            return list.__getitem__(self, r)[c]
        return list.__getitem__(self, k)

    @property
    def flat(self):
        for row in self:
            yield from (row if isinstance(row, list) else [row])

    def ravel(self):
        return list(self.flat)

    flatten = ravel


class Figure:
    """Wrapper of pyw::Figure."""

    def __init__(self, figsize=None, dpi=None, num=None):
        w, h = figsize or rcParams["figure.figsize"]
        self._fig = _pyw.Figure(float(w), float(h), float(dpi or rcParams["figure.dpi"]))
        self._axes = []
        self.number = num

    def add_subplot(self, *args, **kw):
        if not args:
            args = (1, 1, 1)
        if len(args) == 1:
            n = int(args[0])
            args = (n // 100, (n // 10) % 10, n % 10)
        core = self._fig.add_subplot(int(args[0]), int(args[1]), int(args[2]))
        for ax in self._axes:
            if ax._ax.grid_cell() == core.grid_cell():
                return ax
        ax = Axes(self, core)
        self._axes.append(ax)
        return ax

    @property
    def axes(self):
        return list(self._axes)

    def gca(self):
        return self._axes[-1] if self._axes else self.add_subplot(1, 1, 1)

    def subplots(self, nrows=1, ncols=1, squeeze=True):
        grid = [[self.add_subplot(nrows, ncols, r * ncols + c + 1) for c in range(ncols)] for r in range(nrows)]
        if squeeze and nrows == ncols == 1:
            return grid[0][0]
        if squeeze and (nrows == 1 or ncols == 1):
            return _AxesGrid([a for row in grid for a in row])
        return _AxesGrid(grid)

    def suptitle(self, t, **kw):
        self._fig.suptitle(str(t))

    def tight_layout(self, **kw):
        self._fig.tight_layout()

    def set_size_inches(self, w, h=None):
        if h is None:
            w, h = w
        self._fig.set_size_inches(float(w), float(h))

    def colorbar(self, mappable=None, ax=None, label="", **kw):
        target = ax or (mappable.axes if mappable is not None else self.gca())
        target._ax.colorbar(str(label))

    def to_svg(self):
        return self._fig.to_svg()

    def savefig(self, fname, format=None, **kw):
        fmt = (format or str(fname).rsplit(".", 1)[-1]).lower()
        if fmt != "svg":
            raise ValueError(f"Format '{fmt}' is not supported (this matplotlib renders SVG only; use a .svg name)")
        self._fig.savefig(str(fname))

    def clear(self):
        self._fig.clear()
        self._axes = []

    clf = clear

    def show(self):
        _display(self)

    def _repr_svg_(self):
        return self.to_svg()


# ---- pyplot state --------------------------------------------------------------------------------------

_figures = {}
_current = None
display_hook = None  # callable(svg_text) set by the host; overrides _pywhost


def _display(fig):
    svg = fig.to_svg()
    if display_hook is not None:
        display_hook(svg)
        return
    try:
        import _pywhost
    except ImportError:
        _pywhost = None
    if _pywhost is not None:
        _pywhost.display_svg(svg)
        return
    name = f"figure_{fig.number}.svg"
    with open(name, "w") as f:
        f.write(svg)
    print(f"[matplotlib] figure saved to {name}")


def figure(num=None, figsize=None, dpi=None, **kw):
    global _current
    if num is not None and num in _figures:
        _current = _figures[num]
        return _current
    if num is None:
        num = max(_figures, default=0) + 1
    fig = Figure(figsize, dpi, num)
    _figures[num] = fig
    _current = fig
    return fig


def gcf():
    return _current if _current is not None else figure()


def gca():
    return gcf().gca()


def subplot(*args):
    return gcf().add_subplot(*args)


def subplots(nrows=1, ncols=1, figsize=None, dpi=None, squeeze=True, **kw):
    kw.pop("sharex", None)
    kw.pop("sharey", None)
    fig = figure(figsize=figsize, dpi=dpi)
    return fig, fig.subplots(nrows, ncols, squeeze)


def close(fig=None):
    global _current
    if fig == "all":
        _figures.clear()
        _current = None
        return
    target = _current if fig is None else (fig if isinstance(fig, Figure) else _figures.get(fig))
    for k, v in list(_figures.items()):
        if v is target:
            del _figures[k]
    if _current is target:
        _current = _figures[max(_figures)] if _figures else None


def clf():
    gcf().clear()


def cla():
    gca().cla()


def show(*args, **kw):
    for num in sorted(_figures):
        _display(_figures[num])
    close("all")


def savefig(fname, **kw):
    gcf().savefig(fname, **kw)


def suptitle(t, **kw):
    gcf().suptitle(t)


def tight_layout(**kw):
    gcf().tight_layout()


def colorbar(mappable=None, ax=None, label="", **kw):
    gcf().colorbar(mappable, ax, label)


def _forward(name):
    def f(*args, **kw):
        return getattr(gca(), name)(*args, **kw)
    f.__name__ = name
    f.__doc__ = f"pyplot.{name}: Axes.{name} on the current axes."
    return f


for _name in ("plot", "scatter", "bar", "barh", "hist", "fill_between", "errorbar", "axhline", "axvline",
              "imshow", "contour", "contourf", "pie", "text", "annotate", "grid", "legend", "axis"):
    globals()[_name] = _forward(_name)


def title(t, **kw):
    gca().set_title(t)


def xlabel(t, **kw):
    gca().set_xlabel(t)


def ylabel(t, **kw):
    gca().set_ylabel(t)


def xlim(*args, **kw):
    if args or kw:
        gca().set_xlim(*args, **kw)
    return gca().get_xlim()


def ylim(*args, **kw):
    if args or kw:
        gca().set_ylim(*args, **kw)
    return gca().get_ylim()


def xscale(s):
    gca().set_xscale(s)


def yscale(s):
    gca().set_yscale(s)


def xticks(ticks=None, labels=None, **kw):
    if ticks is not None:
        gca().set_xticks(ticks, labels)


def yticks(ticks=None, labels=None, **kw):
    if ticks is not None:
        gca().set_yticks(ticks, labels)


def get_fignums():
    return sorted(_figures)


def ion():
    pass


def ioff():
    pass
