import numpy as np

def _ds(x, y):
    """Distance between consecutive points."""
    dx = np.roll(x, -1) - x
    dy = np.roll(y, -1) - y
    return np.sqrt(dx**2 + dy**2)