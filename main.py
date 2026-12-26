from pathlib import Path

import matplotlib.pyplot as plt

from src.solver import QuasiSteadySolver
from src.track import Track
from src.vehicle import PointMass

car = PointMass.from_toml("data/vehicles/f1_2019_like.toml")
track = Track.from_csv("data/tracks/Spa_raceline.csv", name="Spa Francorchamps")
result = QuasiSteadySolver(car, track).run()
print(f"{car.name} at {track.name}: {result.lap_time:.2f} s")

summary = result.plot_summary(title=f"{car.name} at {track.name}")
track_map = result.plot_map(track, title=f"{car.name} at {track.name}")

out_dir = Path(__file__).parent / "results"
out_dir.mkdir(exist_ok=True)
summary.savefig(out_dir / "summary.png", dpi=150)
track_map.savefig(out_dir / "track_map.png", dpi=150)
print(f"Plots saved in {out_dir}")

plt.show()      # opens the windows; the script ends when you close them
