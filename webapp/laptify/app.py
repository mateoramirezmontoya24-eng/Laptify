"""Connects the Laptify code in src/ with the web page.

run(params) simulates one lap and returns it as JSON. It runs both in the
browser (Pyodide) and in normal Python (precompute.py), from the root folder.
"""

import json
import sys
from unittest.mock import MagicMock

# The page draws its own plots and uses the track points as they are, so the browser
# doesn't need to download matplotlib (result.py) and SciPy (Track.resample).
for name in ("matplotlib", "matplotlib.pyplot", "matplotlib.collections",
             "matplotlib.colors", "scipy", "scipy.interpolate"):
    sys.modules[name] = MagicMock()

from src.solver import QuasiSteadySolver    # noqa: E402
from src.track import Track                 # noqa: E402
from src.vehicle import G, PointMass        # noqa: E402


def make_car(name, setup=None):
    """The car from its toml file, with the slider values on top."""
    car = PointMass.from_toml(f"data/vehicles/{name}.toml")
    if setup:
        car.mass = setup["mass"]
        car.tire.mu_x = car.tire.mu_y = setup["mu"]
        car.aero.ClA = setup["ClA"]
        car.aero.CdA = setup["CdA"]
        car.powertrain.P_max = setup["P_kW"] * 1000
    return car


def run(params_json):
    """params: track, line ("raceline" or "centreline"), car, setup (optional)."""
    p = json.loads(params_json)
    suffix = "_raceline" if p["line"] == "raceline" else ""
    track = Track.from_csv(f"data/tracks/{p['track']}{suffix}.csv", name=p["track"])
    car = make_car(p["car"], p.get("setup"))
    result = QuasiSteadySolver(car, track).run()

    def r(values, digits):
        return [round(float(value), digits) for value in values]

    return json.dumps({
        "lap_time": round(float(result.lap_time), 3),
        "length": round(float(track.length()), 1),
        "setup": {"mass": car.mass, "mu": car.tire.mu_x, "ClA": car.aero.ClA,
                  "CdA": car.aero.CdA, "P_kW": car.powertrain.P_max / 1000},
        "x": r(track.x, 1), "y": r(track.y, 1),
        "s": r(result.s, 1), "t": r(result.t, 3), "v": r(result.v * 3.6, 1),
        "ax": r(result.ax / G, 3), "ay": r(result.ay / G, 3),
    })
