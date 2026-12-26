"""Bring the web app up to date with src/ and data/, then copy it to the website folder.

    python webapp/laptify/update.py            # rebuild, copy and check
    python webapp/laptify/update.py --check    # only check, change nothing
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WEBSITE = ROOT.parents[2] / "mateo-website/website-deploy/mateo-website/apps/laptify"


def source_files():
    """Every file the browser gets: name in the bundle -> path on this computer."""
    files = {"app.py": HERE / "app.py"}
    for pattern in ("src/*.py", "data/tracks/*.csv", "data/vehicles/*.toml"):
        for path in sorted(ROOT.glob(pattern)):
            files[path.relative_to(ROOT).as_posix()] = path
    return files


def check(folder):
    """Compare the bundle in `folder` with the source files, one by one."""
    print(f"\n{folder / 'bundle.json'}")
    if not (folder / "bundle.json").exists():
        print("  not found")
        return False
    bundle = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
    files = source_files()
    ok = True
    for name in sorted(bundle.keys() | files.keys()):
        if name not in files:
            state = "ONLY IN THE BUNDLE"
        elif name not in bundle:
            state = "MISSING IN THE BUNDLE"
        elif bundle[name] != files[name].read_text(encoding="utf-8"):
            state = "DIFFERENT"
        else:
            state = "same"
        ok = ok and state == "same"
        print(f"  {state:21} {name}")
    return ok


if "--check" not in sys.argv:
    for script in ("build_bundle.py", "precompute.py"):
        subprocess.run([sys.executable, HERE / script], check=True)
    if WEBSITE.parent.exists():
        shutil.copytree(HERE / "data", WEBSITE / "data", dirs_exist_ok=True)
        for name in ("index.html", "bundle.json", "TRACK_DATA_LICENSE.txt"):
            shutil.copy(HERE / name, WEBSITE / name)

print(f"\nComparing with the files in {ROOT}")
folders = [HERE] + ([WEBSITE] if WEBSITE.parent.exists() else [])
results = [check(folder) for folder in folders]
if len(folders) == 1:
    print(f"\nWebsite folder not found, so nothing was copied: {WEBSITE}")
print("\nEverything matches." if all(results) else "\nNot up to date. Run this script without --check.")
sys.exit(not all(results))
