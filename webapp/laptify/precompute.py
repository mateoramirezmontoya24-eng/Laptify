"""Save the laps of the standard cars, so the page has results before Python starts.

    python webapp/laptify/precompute.py
"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(HERE)]

import app  # noqa: E402

(HERE / "data").mkdir(exist_ok=True)
for track in ("Spa", "Monza", "Catalunya"):
    for line in ("raceline", "centreline"):
        for car in ("f1_2019_like", "fs_car"):
            lap = app.run(json.dumps({"track": track, "line": line, "car": car}))
            (HERE / "data" / f"{track}_{line}_{car}.json").write_text(lap, encoding="utf-8")
            print(f"{track:10} {line:11} {car:13} {json.loads(lap)['lap_time']:.3f} s")
