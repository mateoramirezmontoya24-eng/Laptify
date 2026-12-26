"""Lap time solvers: combine a vehicle and a track into a LapResult."""

import numpy as np

from src.result import LapResult
from src.utils import _ds


class LapSolver:
    """Extend this for each solution method: implement `run()`."""

    def __init__(self, vehicle, track):
        self.vehicle = vehicle
        self.track = track

    def run(self) -> LapResult:
        """Simulate one lap."""
        raise NotImplementedError


class QuasiSteadySolver(LapSolver):
    """Forward-backward method. Needs the limits interface of the vehicle."""

    def corner_limit(self):
        """Speed limit at each point, from curvature alone."""
        return np.array([self.vehicle.corner_speed(k) for k in self.track.curvature()])

    def forward_pass(self, v):
        """Lower v where the car cannot accelerate fast enough."""
        v = v.copy()
        kappa = self.track.curvature()
        ds = _ds(self.track.x, self.track.y)
        n = len(v)
        start = np.argmin(v)

        for j in range(n):
            i = (start + j) % n
            _, ax_max = self.vehicle.accel_limits(v[i], kappa[i])
            v_new = max(v[i]**2 + 2 * ax_max * ds[i], 0) ** 0.5
            v[(i + 1) % n] = min(v_new, v[(i + 1) % n])

        return v

    def backward_pass(self, v):
        """Lower v where the car cannot brake in time."""
        v = v.copy()
        kappa = self.track.curvature()
        ds = _ds(self.track.x, self.track.y)
        n = len(v)
        start = np.argmin(v)

        for j in range(n):
            i = (start - 1 - j) % n
            ax_min, _ = self.vehicle.accel_limits(v[(i + 1) % n], kappa[(i + 1) % n])
            v_new = max(v[(i + 1) % n]**2 - 2 * ax_min * ds[i], 0) ** 0.5
            v[i] = min(v_new, v[i])

        return v

    def run(self):
        # 1. v = corner_limit()
        # 2. start both passes at the slowest point, so the lap closes on itself
        # 3. v = forward_pass(v), then v = backward_pass(v)
        # 4. ax from v dv/ds, ay = v^2 kappa, t from integrating ds / v
        v = self.corner_limit()
        v = self.forward_pass(v)
        v = self.backward_pass(v)

        dt = 2 * _ds(self.track.x, self.track.y) / (v + np.roll(v, -1))
        ax = (np.roll(v, -1)**2 - v**2) / (2 * _ds(self.track.x, self.track.y))
        ay = v**2 * self.track.curvature()

        s = self.track.arc_length()
        t = np.concatenate(([0], np.cumsum(dt[:-1])))
        lap_time = np.sum(dt)
        return LapResult(s, t, v, ax, ay, lap_time)
