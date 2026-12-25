"""The path the car follows: coordinates, arc length and curvature."""

import numpy as np
from scipy.interpolate import CubicSpline

from src.utils import _ds

class Track:
    """Closed path. The last point connects back to the first one.

    Works for a centreline (with widths) or a raceline (without them).
    """

    def __init__(self, x, y, w_right=None, w_left=None, name=""):
        self.x = np.asarray(x, dtype=float)     # m
        self.y = np.asarray(y, dtype=float)     # m
        self.w_right = w_right                  # m, None for a raceline
        self.w_left = w_left                    # m, None for a raceline
        self.name = name

    @classmethod
    def from_csv(cls, path, name=""):
        """Read columns x, y and, if present, w_right, w_left."""
        columns = np.loadtxt(path, delimiter=",", comments="#", unpack=True)
        return cls(*columns, name=name)

    def arc_length(self):
        """Distance s from the first point to each point [m]."""
        ds = _ds(self.x, self.y)
        return np.concatenate(([0], np.cumsum(ds[:-1])))

    def length(self):
        """Lap length, including the segment that closes the loop [m]."""
        ds = _ds(self.x, self.y)
        return np.sum(ds)

    def curvature(self):
        """Signed curvature at each point, positive for left turns [1/m]."""
        dx = (np.roll(self.x, -1) - np.roll(self.x, 1))/2
        dy = (np.roll(self.y, -1) - np.roll(self.y, 1))/2
        ddx = np.roll(self.x, -1) - 2 * self.x + np.roll(self.x, 1)
        ddy = np.roll(self.y, -1) - 2 * self.y + np.roll(self.y, 1)
        return (dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5

    def resample(self, ds):
        """Return a new Track with points evenly spaced by about ds."""
        n = int(np.ceil(self.length() / ds))

        s_closed = np.append(self.arc_length(), self.length())
        s_res = np.linspace(0, self.length(), n, endpoint=False)

        cs_x = CubicSpline(s_closed, np.append(self.x, self.x[0]), bc_type="periodic")
        cs_y = CubicSpline(s_closed, np.append(self.y, self.y[0]), bc_type="periodic")
        x_new = cs_x(s_res)
        y_new = cs_y(s_res)

        if self.w_right is not None and self.w_left is not None:
            cs_wr = CubicSpline(s_closed, np.append(self.w_right, self.w_right[0]), bc_type="periodic")
            cs_wl = CubicSpline(s_closed, np.append(self.w_left, self.w_left[0]), bc_type="periodic")
            w_right_new = cs_wr(s_res)
            w_left_new = cs_wl(s_res)
        else:
            w_right_new = None
            w_left_new = None
        return Track(x_new, y_new, w_right_new, w_left_new, name=self.name)
