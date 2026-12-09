"""Minimal matplotlib for the pyw wasm interpreter.

Rendering is done by the C++ core (``_pyw.Figure`` / ``_pyw.Axes``, bound by
rosetta from include/pyw/plot.h) into SVG. ``pyplot.show()`` hands each SVG to
the host page through ``_pywhost.display_svg`` when it exists, and otherwise
writes ``figure_<n>.svg`` to the working directory.
"""

__version__ = "0.1.0+pyw"

rcParams = {
    "figure.figsize": [6.4, 4.8],
    "figure.dpi": 100.0,
    "axes.grid": False,
    "lines.linewidth": 1.5,
    "lines.markersize": 6.0,
}


def use(backend, force=True):
    """Backends are not selectable: every figure renders to SVG."""


def get_backend():
    return "svg"
