"""Output of a lap simulation, the same for every solver."""

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

G = 9.81  # m/s^2

# plot style, shared by every figure
INK = "#191919"
MUTED = "#666666"
BASELINE = "#c2c2c2"
BLUE = "#257de0"
SPEED_CMAP = LinearSegmentedColormap.from_list(
    "speed", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # light = slow
)
STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"],     # the second one is the fallback
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": BASELINE,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "lines.linewidth": 1.5,
    "lines.solid_joinstyle": "round",
}


@dataclass
class LapResult:
    s: np.ndarray           # distance [m]
    t: np.ndarray           # time at each s [s]
    v: np.ndarray           # speed [m/s]
    ax: np.ndarray          # longitudinal acceleration [m/s^2]
    ay: np.ndarray          # lateral acceleration [m/s^2]
    lap_time: float         # s, including the segment that closes the lap
    channels: dict = field(default_factory=dict)    # model-specific, e.g. axle loads

    # Each method returns the figure: use plt.show() or fig.savefig(path).

    def plot_speed(self, x="distance", title="Speed"):
        """Speed against distance, or against time with x="time"."""
        with plt.rc_context(STYLE):
            fig, axes = plt.subplots(figsize=(10, 4), layout="constrained")
            self._draw_speed(axes, x)
            axes.set_xlabel(self._x_axis(x)[1])
            axes.set_title(title)
        return fig

    def plot_gg(self, title="g-g diagram"):
        """Longitudinal against lateral acceleration, coloured by speed."""
        with plt.rc_context(STYLE):
            fig, axes = plt.subplots(figsize=(7, 6), layout="constrained")
            self._draw_gg(axes)
            axes.set_title(title)
        return fig

    def plot_map(self, track, title="Track map"):
        """The path coloured by speed. Use the same track as in the simulation."""
        if len(track.x) != len(self.v):
            raise ValueError("track and result have a different number of points")
        with plt.rc_context(STYLE):
            fig, axes = plt.subplots(figsize=(9, 7), layout="constrained")
            self._draw_map(axes, track)
            axes.set_title(title)
        return fig

    def plot_summary(self, x="distance", title="Lap"):
        """Speed, both accelerations and the g-g diagram in one figure."""
        with plt.rc_context(STYLE):
            fig = plt.figure(figsize=(14, 7.5), layout="constrained")
            grid = fig.add_gridspec(3, 2, width_ratios=(1.7, 1), height_ratios=(2, 1, 1))
            speed = fig.add_subplot(grid[0, 0])
            longitudinal = fig.add_subplot(grid[1, 0], sharex=speed)
            lateral = fig.add_subplot(grid[2, 0], sharex=speed)
            gg = fig.add_subplot(grid[:, 1])

            self._draw_speed(speed, x)
            self._draw_accel(longitudinal, x, self.ax)
            self._draw_accel(lateral, x, self.ay)
            self._draw_gg(gg)

            speed.set_title("Speed")
            longitudinal.set_title("Longitudinal acceleration (braking is negative)")
            lateral.set_title("Lateral acceleration (left turns are positive)")
            gg.set_title("g-g diagram")
            speed.tick_params(labelbottom=False)
            longitudinal.tick_params(labelbottom=False)
            lateral.set_xlabel(self._x_axis(x)[1])

            minutes, seconds = divmod(round(self.lap_time, 3), 60)
            fig.suptitle(f"{title}  |  {minutes:.0f}:{seconds:06.3f}",
                         x=0.01, ha="left", fontsize=16, fontweight="bold")
        return fig

    # --- drawing helpers: each one fills the given axes ---

    def _x_axis(self, x):
        """Return the values and the label of the horizontal axis."""
        if x == "distance":
            return self.s, "Distance [m]"
        if x == "time":
            return self.t, "Time [s]"
        raise ValueError(f"x must be 'distance' or 'time', not {x!r}")

    def _draw_speed(self, axes, x):
        values, _ = self._x_axis(x)
        kmh = self.v * 3.6
        axes.plot(values, kmh, color=BLUE)
        axes.set_ylabel("Speed [km/h]")
        axes.set_xlim(values[0], values[-1])
        axes.set_ylim(0, 1.15 * kmh.max())
        # label only the fastest and the slowest point
        for i, offset, va in ((kmh.argmax(), 7, "bottom"), (kmh.argmin(), -7, "top")):
            axes.plot(values[i], kmh[i], "o", color=BLUE, markersize=7,
                      markeredgecolor="white", markeredgewidth=1.5)
            position = values[i] / values[-1]
            ha = "left" if position < 0.05 else "right" if position > 0.95 else "center"
            axes.annotate(f"{kmh[i]:.0f} km/h", (values[i], kmh[i]), xytext=(0, offset),
                          textcoords="offset points", ha=ha, va=va)

    def _draw_accel(self, axes, x, accel):
        values, _ = self._x_axis(x)
        axes.axhline(0, color=BASELINE, linewidth=1)
        axes.plot(values, accel / G, color=BLUE)
        axes.set_ylabel("[g]")

    def _draw_gg(self, axes):
        axes.axhline(0, color=BASELINE, linewidth=1)
        axes.axvline(0, color=BASELINE, linewidth=1)
        points = axes.scatter(self.ay / G, self.ax / G, c=self.v * 3.6, cmap=SPEED_CMAP,
                              s=16, linewidths=0, zorder=2)
        axes.set_aspect("equal", adjustable="datalim")
        axes.set_xlabel("Lateral [g]  (left turns are positive)")
        axes.set_ylabel("Longitudinal [g]  (braking is negative)")
        bar = axes.figure.colorbar(points, ax=axes, shrink=0.6, aspect=30,
                                   label="Speed [km/h]")
        bar.outline.set_visible(False)

    def _draw_map(self, axes, track):
        # one segment from each point to the next, including the closing one
        points = np.column_stack((track.x, track.y))
        segments = np.stack((points, np.roll(points, -1, axis=0)), axis=1)
        speed = (self.v + np.roll(self.v, -1)) / 2 * 3.6
        line = axes.add_collection(
            LineCollection(segments, array=speed, cmap=SPEED_CMAP, linewidths=5,
                           capstyle="round")
        )
        axes.set_aspect("equal", adjustable="datalim")
        axes.margins(0.08)
        axes.autoscale_view()
        axes.set_axis_off()

        # start point, and an arrow beside the track in the driving direction
        start = points[0]
        ahead = points[5 % len(points)] - start
        ahead = ahead / np.hypot(*ahead)
        side = np.array([-ahead[1], ahead[0]])
        if side @ (points.mean(axis=0) - start) > 0:
            side = -side    # keep it outside the circuit
        size = np.ptp(points, axis=0).max()
        tail = start + 0.05 * size * side
        axes.plot(*start, "o", color=INK, markersize=9,
                  markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        axes.annotate("", tail + 0.08 * size * ahead, tail,
                      arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 1.5})
        axes.annotate("Start", tail - 0.025 * size * ahead, ha="center", va="center")

        bar = axes.figure.colorbar(line, ax=axes, shrink=0.6, aspect=30,
                                   label="Speed [km/h]")
        bar.outline.set_visible(False)
