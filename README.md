# An Embedded Python Interpreter in a Web Browser

CPython compiled to WebAssembly, with a basic **numpy** and **matplotlib** whose machinery is written in C++ and bound to Python by [rosetta](https://github.com/rosetta-bindings/rosetta).

<p align="center">
  <a href="https://rosetta-bindings.github.io/pyw/">
    <img src="docs/launch.svg" width="650" alt="Launch the interpreter">
  </a>
</p>

## What is supported

**numpy** — `float64` / `int64` / `bool` arrays of any rank; broadcasting arithmetic, comparisons and logic; basic, boolean and integer-array indexing and assignment; ~35 ufuncs; reductions with `axis` (`sum mean std var min max argmin argmax prod any all median ptp`); `cumsum cumprod diff sort argsort unique where clip round`; `reshape transpose concatenate stack vstack hstack tile repeat flip roll meshgrid`; `dot @ outer cross`; `linalg.solve inv det norm eigvalsh lstsq matrix_power`; `polyfit polyval interp histogram convolve trapezoid percentile cov corrcoef`; `random` (`seed rand randn normal uniform randint choice permutation shuffle`, `default_rng`). Arrays print like numpy (same number formatting and line wrapping).

**matplotlib.pyplot** — `plot` (format strings, colors, line styles, markers), `scatter` (sizes, colors, colormaps), `bar`/`barh` (categorical, stacked), `hist` (bar/step, density), `fill_between`, `errorbar`, `axhline`/`axvline`, `imshow`, `contourf`, `contour` (levels as a count or values, `colors`, `cmap`, `linewidths`, `linestyles`; negative levels dashed when single-colored), `pie`, `text` (with a mathtext subset: `$\alpha^2$`), `subplots`, `colorbar`, `legend` (`loc="best"` avoids the data), `grid`, `title`/`xlabel`/`ylabel`/`suptitle`, `xlim`/`ylim`, `xticks`/`yticks`, log scales, `axis("off"/"equal")`, `tight_layout`, `savefig("*.svg")`, `show()`. 15 colormaps (+ `_r`), the tab10 cycle, CSS colors.

**pandas** (pure Python, on top of pyw's numpy) — `read_csv` (`sep`, `\s+`, `header`, `names`, `usecols`, `skiprows`, `nrows`, `comment`, `decimal`, `index_col`; int/float/string inference, NA markers → `NaN`); `Series` and `DataFrame` with column access (`df["a"]`, `df.a`, `df[["a", "b"]]`), boolean filtering, `iloc`/`loc`, `apply`/`map`, element-wise arithmetic and comparisons, `sum mean std var min max median quantile count describe value_counts`, `isna fillna dropna sort_values head tail drop rename assign concat`, `to_numpy`, `to_csv`; prints like pandas. Checked against the real pandas by `tests/diff_pandas.py`.

**The page** — projects kept in the browser (IndexedDB), each a tree of files shown in an explorer: new file or folder, rename (a name with `/` moves it), delete, upload or drop files and whole folders, download a file (Ctrl/Cmd+S) or the project as a `.zip`, open a `.zip` as a project. Run runs the open `.py` file with the project as the working directory and on `sys.path`, so `from geology.tools import f` and `pd.read_csv("data/fractures.csv")` work; files the code writes or deletes show up in the explorer.

## Known differences

- Slicing copies; it does not return views (`a[1:3, 0] = v` writes, `a[1:3][0] = v` does not).
- Scalars come back as Python `float` / `int` / `bool`, not `np.float64`.
- Figures are SVG only (`savefig("x.png")` raises); in the browser they are shown inline.
- Python runs in a Web Worker. Stop raises `KeyboardInterrupt` (variables kept) when the page is cross-origin isolated (`web/serve.py` sends the headers); elsewhere, GitHub Pages included, or when a long C++ call does not return within 2 s, it restarts the interpreter and the variables are lost.
- pandas: the index is a plain list (no MultiIndex, `groupby` or dates), `df.columns` is a list, string columns are `object`, and `to_numpy` needs numeric columns.

## All rosetta

The manifest's `"targets": ["python", "python-wasm", "markdown"]` produces both interpreters' bindings from the same pybind11 source: `bindings/python/` is the native module the tests import, and `bindings/python-wasm/` is that source plus the Emscripten project that cross-builds CPython and links `_pyw` into it as a built-in module. What is left by hand is pyw's own: `web/host.cpp` (the JavaScript bridge), the page, and the Python layers in `python/`.