"""Pack the files the browser needs into bundle.json. Run it after changing src/ or data/.

    python webapp/laptify/build_bundle.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

bundle = {"app.py": (HERE / "app.py").read_text(encoding="utf-8")}
for pattern in ("src/*.py", "data/tracks/*.csv", "data/vehicles/*.toml"):
    for path in sorted(ROOT.glob(pattern)):
        bundle[path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8")

(HERE / "bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
print(f"bundle.json: {len(bundle)} files")
