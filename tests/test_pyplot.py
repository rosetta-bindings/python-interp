#!/usr/bin/env python3
"""Smoke test of the pyw matplotlib: every pyplot entry point renders well-formed SVG.

    python3 tests/test_pyplot.py     # writes the figures to tests/out/
"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "bindings" / "python")]

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

assert np.__file__.startswith(str(ROOT)), "the pyw numpy must shadow any installed one"

OUT = ROOT / "tests" / "out"
OUT.mkdir(exist_ok=True)
os.chdir(OUT)
x = np.linspace(0, 2 * np.pi, 50)
rng = np.random.default_rng(3)

CASES = {
    "plot": lambda: (plt.plot(x, np.sin(x), "r--o", label="sin", markersize=3), plt.legend(), plt.grid()),
    "plot_y_only": lambda: plt.plot([1, 4, 9, 16]),
    "plot_multi": lambda: plt.plot(x, np.sin(x), x, np.cos(x), "g:"),
    "plot_2d_y": lambda: plt.plot(np.stack([np.sin(x), np.cos(x)], axis=1)),
    "scatter": lambda: plt.scatter(rng.normal(size=50), rng.normal(size=50), s=rng.uniform(5, 80, 50), c="tab:red", alpha=0.5),
    "scatter_cmap": lambda: (plt.scatter(x, np.sin(x), c=x, cmap="viridis_r"), plt.colorbar()),
    "bar": lambda: plt.bar(["a", "b", "c"], [3, 1, 2], color="C2", edgecolor="k"),
    "barh": lambda: plt.barh([0, 1, 2], [3, 1, 2]),
    "bar_stacked": lambda: (plt.bar([0, 1], [1, 2], label="x"), plt.bar([0, 1], [2, 1], bottom=[1, 2], label="y"), plt.legend(loc="upper left")),
    "hist": lambda: plt.hist(rng.normal(size=500), bins=20, density=True),
    "hist_step": lambda: plt.hist(rng.normal(size=500), bins=20, histtype="step"),
    "hist_edges": lambda: plt.hist([1, 2, 2, 3, 5], bins=[0, 2, 4, 6]),
    "fill_between": lambda: plt.fill_between(x, np.sin(x), 0, alpha=0.3),
    "errorbar": lambda: plt.errorbar([1, 2, 3], [1, 4, 9], yerr=[0.5, 1, 1.5], xerr=0.1, fmt="o", capsize=3),
    "lines": lambda: (plt.axhline(0.5, color="k", ls="--"), plt.axvline(2, color="r")),
    "imshow": lambda: (plt.imshow(np.arange(12).reshape(3, 4), cmap="hot"), plt.colorbar(label="v")),
    "contourf": lambda: plt.contourf(*np.meshgrid(x, x), np.sin(np.meshgrid(x, x)[0]) * np.cos(np.meshgrid(x, x)[1])),
    "contour": lambda: (plt.contourf(*np.meshgrid(x, x), np.sin(np.meshgrid(x, x)[0]) * np.cos(np.meshgrid(x, x)[1]), levels=10),
                        plt.contour(*np.meshgrid(x, x), np.sin(np.meshgrid(x, x)[0]) * np.cos(np.meshgrid(x, x)[1]), levels=10,
                                    colors="white", linewidths=0.5)),
    "contour_cmap": lambda: (plt.contour(x, x, np.sin(np.meshgrid(x, x)[0]) * np.cos(np.meshgrid(x, x)[1]), [-0.5, 0, 0.5],
                                         cmap="plasma", linestyles="--"), plt.colorbar()),
    "pie": lambda: plt.pie([1, 2, 3], labels=["a", "b", "c"], autopct="%.1f%%"),
    "text_math": lambda: (plt.plot([0, 1]), plt.text(0.5, 0.5, r"$\alpha^2 + \beta_i$", ha="center"), plt.title(r"$E = mc^2$")),
    "log": lambda: (plt.plot([1, 10, 100], [1, 1e3, 1e6]), plt.xscale("log"), plt.yscale("log")),
    "limits_ticks": lambda: (plt.plot(x, np.sin(x)), plt.xlim(0, 3), plt.ylim(-2, 2), plt.xticks([0, 1.5, 3], ["zero", "mid", "end"])),
    "axis_off": lambda: (plt.plot([0, 1]), plt.axis("off")),
    "subplots": lambda: _subplots(),
}


def _subplots():
    fig, axs = plt.subplots(2, 2, figsize=(8, 6))
    for i, ax in enumerate(axs.flat):
        ax.plot(x, np.sin(x + i))
        ax.set(title=f"panel {i}", xlabel="x", ylabel="y")
    fig.suptitle("grid")
    plt.tight_layout()


failures = 0
for name, fn in CASES.items():
    plt.figure()
    try:
        fn()
        svg = plt.gcf().to_svg()
        ET.fromstring(svg)
        plt.savefig(f"{name}.svg")
        print(f"ok    {name}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    plt.close()

# errors surface as Python exceptions with the C++ message
for bad, expected in [(lambda: plt.plot([1, 2], [1]), ValueError), (lambda: plt.plot([1], [1], color="nocolor"), ValueError),
                      (lambda: plt.savefig("x.png"), ValueError), (lambda: plt.imshow(np.zeros((2, 2)), cmap="nope"), ValueError),
                      (lambda: plt.contour(np.zeros((2, 2)), colors="nocolor"), ValueError)]:
    plt.figure()
    try:
        bad()
        failures += 1
        print("FAIL  expected", expected.__name__)
    except expected as exc:
        print(f"ok    raises {expected.__name__}: {exc}")
    plt.close()

print(f"{len(CASES)} figures written to {OUT}" if not failures else f"{failures} failure(s)")
sys.exit(1 if failures else 0)
