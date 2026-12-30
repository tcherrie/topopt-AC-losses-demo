"""Fixes pyodide-lock.json after `jupyter lite build` (webgui display).

Usage: python tools/fix_pyodide_lock.py dist

1. The hash for widgetsnbextension contained within the NGSolve archive dates back
   to an older version of jupyterlite-pyodide-kernel, causing the browser to reject the file.
2. As of 2026, netgen.webgui uses anywidget for display, which is missing from the archive.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ANYWIDGET = {
    "anywidget": ("0.11.0", ["ipywidgets", "psygnal", "typing-extensions"]),
    "psygnal": ("0.17.0", []),
}

pyodide = Path(sys.argv[1]) / "static" / "pyodide"
lock_file = pyodide / "pyodide-lock.json"
lock = json.loads(lock_file.read_text())
packages = lock["packages"]

widgets = packages["widgetsnbextension"]
wheel = (pyodide / widgets["file_name"]).resolve()
widgets["sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()

for name, (version, depends) in ANYWIDGET.items():
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json") as r:
        urls = json.load(r)["urls"]
    wheel = next(u for u in urls if u["filename"].endswith("-py3-none-any.whl"))
    packages[name] = {
        "name": name, "version": version, "file_name": wheel["url"],
        "install_dir": "site", "sha256": wheel["digests"]["sha256"],
        "package_type": "package", "imports": [name], "depends": depends,
    }

if "anywidget" not in packages["netgen"]["depends"]:
    packages["netgen"]["depends"].append("anywidget")

lock_file.write_text(json.dumps(lock))
print("pyodide-lock.json patched")
