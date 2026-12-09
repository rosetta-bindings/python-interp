#!/usr/bin/env python3
"""Serves the built page locally, cross-origin isolated.

    python3 web/serve.py                 # build-wasm/ on http://localhost:8000
    python3 web/serve.py DIR --port 8080

The COOP/COEP headers make the page cross-origin isolated, which gives it a
SharedArrayBuffer: Stop can then interrupt a run with KeyboardInterrupt and keep the
variables. Served without them (python3 -m http.server, GitHub Pages), Stop restarts
the interpreter instead.
"""

import argparse
import functools
import http.server
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".js": "text/javascript",
        ".wasm": "application/wasm",
    }

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", nargs="?", default=str(root / "build-wasm"))
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    handler = functools.partial(Handler, directory=args.dir)
    with http.server.ThreadingHTTPServer(("localhost", args.port), handler) as server:
        print(f"serving {args.dir} on http://localhost:{args.port}/ (cross-origin isolated)")
        server.serve_forever()


if __name__ == "__main__":
    main()
