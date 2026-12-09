#!/usr/bin/env python3
"""Differential test: the pyw pandas against the real pandas.

Every case is evaluated twice in subprocesses — once with pyw's pandas and numpy on
the path (python/ + the rosetta-built _pyw module), once with the installed pandas —
and values, str() and dtypes are compared.

    python3 tests/diff_pandas.py           # needs pandas installed on the host
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FRACTURES = """id;strike;dip;name
1;30;60;a
2;200;45;b
3;350;80;c
4;95;;d
"""

CASES = [
    "df",
    "df['strike']",
    "df.shape",
    "df.columns",
    "df['dip']",
    "df['strike'].apply(lambda a: a - 180 if a > 180 else a)",
    "df['strike'].apply(np.deg2rad).to_numpy()",
    "df['strike'] * 2 + 1",
    "df['strike'] / 4",
    "df['strike'] > 100",
    "df[df['strike'] > 100]",
    "df[df['strike'] > 100]['name']",
    "df[['id', 'strike']]",
    "df[['id', 'strike']].to_numpy()",
    "df['strike'].mean()",
    "df['strike'].std()",
    "df['dip'].mean()",
    "df['dip'].count()",
    "df['dip'].isna()",
    "df['dip'].fillna(0)",
    "df.dropna()",
    "df['strike'].sum()",
    "df['strike'].min()",
    "df['strike'].max()",
    "df['strike'].median()",
    "df['name'].tolist()",
    "df.iloc[1]['name']",
    "df.iloc[1:3]",
    "df.head(2)",
    "df.tail(2)",
    "df.sort_values('strike')",
    "df.strike",
    "df['name'].map({'a': 1, 'b': 2})",
    "df['strike'].between(0, 100)",
    "len(df)",
    "pd.Series([1.5, 2.25, 3.0], name='x')",
    "pd.DataFrame({'a': [1, 2], 'b': [0.5, 1.5]})",
    "pd.read_csv(io.StringIO('x,y\\n1,2.5\\n3,4'))",
    "pd.read_csv(io.StringIO('1 2\\n3 4'), sep=r'\\s+', header=None)",
    "openFractureFile(path)",
]

STATEMENT_CASES = [
    ("d = df.copy(); d['twice'] = d['strike'] * 2; r = d", "new column"),
    ("r = pd.read_csv(io.StringIO(df.to_csv(index=False)), sep=',')", "to_csv round trip"),
]

USER_FUNCTION = """
def openFractureFile(filename):
    def between0_180(a):
        if a > 180:
            return a - 180
        else:
            return a
    df = pd.read_csv(filename, sep=';')
    strikes = df['strike'].apply(between0_180).apply(deg2rad).to_numpy()
    return np.column_stack([np.cos(strikes), -np.sin(strikes)])
"""


def plain(r):
    """A JSON-friendly value for comparing results."""
    if hasattr(r, "to_dict") and hasattr(r, "columns"):
        return {str(k): v for k, v in r.to_dict("list").items()} | {"__index__": list(r.index)}
    if hasattr(r, "tolist"):
        v = r.tolist()
        return v + [{"__index__": list(r.index)}] if hasattr(r, "index") and not callable(r.index) else v
    if isinstance(r, tuple):
        return list(r)
    if hasattr(r, "item"):
        return r.item()
    if hasattr(r, "__iter__") and not isinstance(r, (str, dict)):
        return [str(x) for x in r]
    return r


def emit():
    import io
    import numpy as np
    import pandas as pd
    from numpy import deg2rad
    path = os.path.join(tempfile.mkdtemp(), "fractures.csv")
    with open(path, "w") as f:
        f.write(FRACTURES)
    base = {"np": np, "pd": pd, "io": io, "deg2rad": deg2rad, "path": path}
    exec(USER_FUNCTION, base)
    out = {}
    jobs = [(c, c, None) for c in CASES] + [(name, None, stmt) for stmt, name in STATEMENT_CASES]
    for key, expr, stmt in jobs:
        try:
            ns = dict(base, df=pd.read_csv(path, sep=";"))
            if stmt is not None:
                exec(stmt, ns)
                r = ns["r"]
            else:
                r = eval(expr, ns)
            dtype = getattr(r, "dtype", "")
            out[key] = {"str": str(r), "value": json.loads(json.dumps(plain(r), default=str)),
                        "dtype": str(dtype)}
        except Exception as exc:  # noqa: BLE001
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(out, default=str))


def close(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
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
        # pandas 3 names string columns "str" (pyw keeps "object"); pandas returns numpy
        # scalars and an Index where pyw returns Python numbers and a list: compare values only
        same_dtype = o["dtype"] in (r["dtype"], "") or (o["dtype"], r["dtype"]) == ("object", "str")
        if not close(o["value"], r["value"]) or (r["dtype"] and not same_dtype):
            value_fail.append((key, (o["value"], o["dtype"]), (r["value"], r["dtype"])))
        elif o["str"] != r["str"].replace("dtype: str", "dtype: object"):
            str_diff.append((key, o["str"], r["str"]))
    n = len(ref)
    print(f"{n - len(value_fail)}/{n} cases agree on values and dtypes, {n - len(value_fail) - len(str_diff)} also print identically")
    for key, a, b in value_fail:
        print(f"\nVALUE MISMATCH  {key}\n  pyw   : {a}\n  pandas: {b}")
    for key, a, b in str_diff:
        print(f"\nPRINT DIFFERS   {key}\n  pyw   :\n{a}\n  pandas:\n{b}")
    return 1 if value_fail else 0


if __name__ == "__main__":
    if "--emit" in sys.argv:
        emit()
    else:
        sys.exit(main())
