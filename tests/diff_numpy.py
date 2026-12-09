#!/usr/bin/env python3
"""Differential test: the pyw numpy against the real numpy.

Every case is evaluated twice in subprocesses — once with pyw's numpy on the
path (python/ + the rosetta-built _pyw module), once with the installed numpy —
and values, str() and dtypes are compared.

    python3 tests/diff_numpy.py            # needs numpy installed on the host
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CASES = [
    "np.arange(12).reshape(3, 4)",
    "np.arange(12).reshape(3, 4)[1]",
    "np.arange(12).reshape(3, 4)[1, 2]",
    "np.arange(12).reshape(3, 4)[:, 1]",
    "np.arange(12).reshape(3, 4)[::2, ::-1]",
    "np.arange(12).reshape(3, 4)[..., -1]",
    "np.arange(12).reshape(3, 4)[None, 1:].shape",
    "np.arange(24).reshape(2, 3, 4)[1, :, 2]",
    "np.arange(24).reshape(2, 3, 4).transpose(2, 0, 1)",
    "np.arange(10)[[1, 5, -1]]",
    "np.arange(12).reshape(3, 4)[[0, 2]]",
    "np.arange(12).reshape(3, 4)[[0, 1], [1, 2]]",
    "np.arange(12).reshape(3, 4)[:, [0, 3]]",
    "np.arange(10)[np.arange(10) % 3 == 0]",
    "np.linspace(0, 1, 5)",
    "np.linspace(0, 1, 7)",
    "np.linspace(-1, 1, 4) * 2.5",
    "np.arange(0, 1, 0.1)",
    "np.arange(5) / 2",
    "np.arange(5) // 2",
    "np.arange(-5, 5) % 3",
    "2 ** np.arange(6)",
    "np.arange(6) ** 2",
    "1 - np.arange(4)",
    "10 / (np.arange(4) + 1)",
    "np.arange(4) > 1",
    "(np.arange(6) > 1) & (np.arange(6) < 4)",
    "~(np.arange(4) > 1)",
    "np.array([[1, 2], [3, 4]]) @ np.array([[5, 6], [7, 8]])",
    "np.array([[1., 2], [3, 4]]).dot([1, 1])",
    "np.dot([1, 2, 3], [4, 5, 6])",
    "np.ones((2, 3)) + np.arange(3)",
    "np.ones((3, 1)) * np.arange(4)",
    "np.zeros((2, 2), dtype=int)",
    "np.full((2, 3), 7)",
    "np.eye(3)",
    "np.eye(3, 4, k=1)",
    "np.identity(2)",
    "np.diag([1, 2, 3])",
    "np.diag(np.arange(9).reshape(3, 3))",
    "np.array([True, False, True])",
    "np.array([1.5, -2.25, 3])",
    "np.array([1e-5, 1.0, 1000.0])",
    "np.array([1e9, 2.5])",
    "np.array([[1.0, 2.0], [3.5, -4.25]])",
    "np.sin(np.linspace(0, np.pi, 5))",
    "np.exp(np.arange(4))",
    "np.sqrt(np.array([1, 4, 9, 2]))",
    "np.log10(np.array([1, 10, 100, 1000]))",
    "np.abs(np.array([-1, 2, -3]))",
    "np.floor(np.array([1.7, -1.2]))",
    "np.sign(np.array([-2., 0., 3.]))",
    "np.round(np.array([1.234, 2.5, 3.5, -0.5]), 0)",
    "np.round(np.array([1.2345, 2.3456]), 2)",
    "np.clip(np.arange(10), 2, 7)",
    "np.arange(12).reshape(3, 4).sum()",
    "np.arange(12).reshape(3, 4).sum(axis=0)",
    "np.arange(12).reshape(3, 4).sum(axis=1)",
    "np.arange(12).reshape(3, 4).mean(axis=0)",
    "np.arange(12).reshape(3, 4).mean()",
    "np.arange(12).reshape(3, 4).std()",
    "np.arange(12).reshape(3, 4).std(axis=1, ddof=1)",
    "np.arange(12).reshape(3, 4).var()",
    "np.arange(12).reshape(3, 4).max(axis=1)",
    "np.arange(12).reshape(3, 4).min()",
    "np.array([3, 1, 4, 1, 5]).argmax()",
    "np.array([[3, 1], [0, 5]]).argmin(axis=0)",
    "np.arange(1, 6).prod()",
    "np.arange(5).cumsum()",
    "np.arange(1, 5).cumprod()",
    "np.cumsum(np.arange(6).reshape(2, 3), axis=1)",
    "np.diff(np.array([1, 4, 9, 16]))",
    "np.diff(np.array([1, 4, 9, 16]), n=2)",
    "np.sort(np.array([3, 1, 2]))",
    "np.sort(np.array([[3, 1, 2], [9, 7, 8]]), axis=0)",
    "np.argsort(np.array([3, 1, 2]))",
    "np.unique(np.array([3, 1, 3, 2, 1]))",
    "np.median(np.array([5, 3, 1, 4]))",
    "np.percentile(np.arange(11), 25)",
    "np.any(np.array([0, 0, 1]))",
    "np.all(np.array([1, 1, 0]))",
    "np.where(np.arange(5) > 2, 1, -1)",
    "np.where(np.array([0, 1, 0, 1]))[0]",
    "np.concatenate([np.arange(3), np.arange(2)])",
    "np.concatenate([np.ones((2, 2)), np.zeros((1, 2))])",
    "np.concatenate([np.ones((2, 2)), np.zeros((2, 1))], axis=1)",
    "np.stack([np.arange(3), np.arange(3)])",
    "np.stack([np.arange(3), np.arange(3)], axis=1)",
    "np.vstack([[1, 2], [3, 4]])",
    "np.hstack([[1, 2], [3]])",
    "np.column_stack([[1, 2], [3, 4]])",
    "np.tile(np.array([1, 2]), 3)",
    "np.repeat(np.array([1, 2]), 2)",
    "np.flip(np.arange(4))",
    "np.roll(np.arange(5), 2)",
    "np.meshgrid(np.arange(3), np.arange(2))[0]",
    "np.meshgrid(np.arange(3), np.arange(2))[1]",
    "np.outer([1, 2], [3, 4, 5])",
    "np.interp(np.array([0.5, 1.5, 3]), [0, 1, 2], [0, 10, 20])",
    "np.polyfit(np.array([0, 1, 2, 3]), np.array([1, 3, 5, 7]), 1)",
    "np.polyval([1, 0, -1], np.array([0, 1, 2]))",
    "np.convolve([1, 2, 3], [0, 1, 0.5])",
    "np.trapezoid(np.array([1, 2, 3]))",
    "np.histogram(np.array([1, 2, 2, 3, 3, 3]), bins=3)[0]",
    "np.histogram(np.array([1, 2, 2, 3, 3, 3]), bins=3)[1]",
    "np.linalg.solve(np.array([[3., 1], [1, 2]]), np.array([9., 8]))",
    "np.linalg.inv(np.array([[4., 7], [2, 6]]))",
    "np.linalg.det(np.array([[1., 2], [3, 4]]))",
    "np.linalg.norm(np.array([3., 4.]))",
    "np.linalg.eigvalsh(np.array([[2., 1], [1, 2]]))",
    "np.isclose(np.array([1.0, 2.0]), np.array([1.0, 2.1]))",
    "np.allclose(np.array([1.0, 2.0]), np.array([1.0, 2.0 + 1e-9]))",
    "np.isnan(np.array([1.0, np.nan]))",
    "np.arange(6).reshape(2, 3).T",
    "np.arange(6).reshape(-1, 2)",
    "np.arange(6).reshape(2, 3).flatten()",
    "np.arange(6).reshape(1, 2, 3).squeeze()",
    "np.expand_dims(np.arange(3), 0)",
    "np.arange(6).reshape(2, 3).astype(float)",
    "np.array([1.7, -1.7]).astype(int)",
    "np.arange(6).reshape(2, 3).tolist()",
    "np.arange(3).dtype",
    "np.linspace(0, 1, 3).dtype",
    "(np.arange(3) > 0).dtype",
    "(np.arange(3) + 0.5).dtype",
    "np.arange(2000)",
    "np.zeros((40, 40))",
    "len(np.zeros((4, 2)))",
    "np.cov(np.array([1., 2, 3, 4]), np.array([2., 4, 6, 9]))",
    "np.corrcoef(np.array([1., 2, 3, 4]), np.array([2., 4, 6, 9]))",
    "np.nan_to_num(np.array([1.0, np.nan, np.inf]))",
    "np.count_nonzero(np.array([0, 1, 2, 0]))",
]

STATEMENT_CASES = [
    ("a = np.zeros((3, 3)); a[1:, 0] = [7, 8]; a[0] = 1; r = a", "slice assignment"),
    ("a = np.arange(10); a[a > 5] = 0; r = a", "mask assignment"),
    ("a = np.arange(10); a[[1, 3]] = -1; r = a", "fancy assignment"),
    ("a = np.arange(6).reshape(2, 3); a[:, 1] = 9; r = a", "column assignment"),
    ("a = np.arange(5); a += 2; r = a", "in-place add"),
    ("a = np.arange(5); a *= 2; r = a", "in-place mul keeps int"),
    ("a = np.arange(5.0); a /= 2; r = a", "in-place div"),
    ("a = np.ones((2, 2)); a[0, 1] = 5; r = a", "element assignment"),
    ("a = np.array([3, 1, 2]); a.sort(); r = a", "in-place sort"),
]


def emit():
    import numpy as np  # noqa: F401 - whichever numpy the path selects
    out = {}
    jobs = [(c, c, None) for c in CASES] + [(name, None, stmt) for stmt, name in STATEMENT_CASES]
    for key, expr, stmt in jobs:
        try:
            ns = {"np": np}
            if stmt is not None:
                exec(stmt, ns)
                r = ns["r"]
            else:
                r = eval(expr, ns)
            value = r.tolist() if hasattr(r, "tolist") else (list(r) if isinstance(r, tuple) else r)
            if hasattr(value, "item"):
                value = value.item()
            out[key] = {"str": str(r), "value": json.loads(json.dumps(value, default=str)),
                        "dtype": str(getattr(r, "dtype", ""))}
        except Exception as exc:  # noqa: BLE001
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(out, default=str))


def close(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def run(env_path):
    env = dict(os.environ)
    if env_path:
        env["PYTHONPATH"] = env_path
    else:
        env.pop("PYTHONPATH", None)
    p = subprocess.run([sys.executable, __file__, "--emit"], env=env, capture_output=True, text=True,
                       cwd=str(Path(__file__).parent))
    if p.returncode != 0:
        sys.exit(p.stderr)
    return json.loads(p.stdout)


def main():
    ours = run(f"{ROOT / 'python'}{os.pathsep}{ROOT / 'bindings' / 'python'}")
    ref = run(None)
    value_fail, str_diff = [], []
    for key, r in ref.items():
        o = ours[key]
        if "error" in r or "error" in o:
            if ("error" in r) != ("error" in o):
                value_fail.append((key, o.get("error", o.get("value")), r.get("error", r.get("value"))))
            continue
        scalar = not isinstance(r["value"], list)  # numpy scalar vs Python scalar: compare values only
        if not close(o["value"], r["value"]) or (r["dtype"] and not scalar and o["dtype"] != r["dtype"]):
            value_fail.append((key, (o["value"], o["dtype"]), (r["value"], r["dtype"])))
        elif o["str"] != r["str"]:
            str_diff.append((key, o["str"], r["str"]))
    n = len(ref)
    print(f"{n - len(value_fail)}/{n} cases agree on values and dtypes, {n - len(value_fail) - len(str_diff)} also print identically")
    for key, a, b in value_fail:
        print(f"\nVALUE MISMATCH  {key}\n  pyw  : {a}\n  numpy: {b}")
    for key, a, b in str_diff:
        print(f"\nPRINT DIFFERS   {key}\n  pyw  : {a!r}\n  numpy: {b!r}")
    return 1 if value_fail else 0


if __name__ == "__main__":
    if "--emit" in sys.argv:
        emit()
    else:
        sys.exit(main())
