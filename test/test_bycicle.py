from pathlib import Path
import pytest

import matplotlib.pyplot as plt

from src.solver import QuasiSteadySolver
from src.track import Track
from src.vehicle import Bicycle

car = Bicycle.from_toml("data/vehicles/fs_car_bycicle.toml")
track = Track.from_csv("data/tracks/Spa_raceline.csv", name="Spa Francorchamps")
result = QuasiSteadySolver(car, track).run()


def test_peak_forces():
    forces = [700, 1400, 2800]
    expected = [1125.4, 2100.0, 3918.7]
    for force, expected_val in zip(forces, expected):
        Fx, _ = car.tire.peak_force(force)
        assert Fx == pytest.approx(expected_val, abs=0.1)

def test_axle_loads():
    v = [0, 20, 20, 20]
    ax = [0, 0, 5, -10]
    front_vals = [1329.1, 1653.1, 1382.1, 2195.0]
    rear_vals = [1417.7, 1813.7, 2084.7, 1271.8]
    for vel, ax_val, front_val, rear_val in zip(v, ax, front_vals, rear_vals):
        Fz_front, Fz_rear = car.axle_loads(vel, ax_val)
        assert Fz_front == pytest.approx(front_val, abs=0.1)
        assert Fz_rear == pytest.approx(rear_val, abs=0.1)

def test_bycicle():
    assert car.corner_speed(0.05) == pytest.approx(18.774, abs=0.1)
    assert car.corner_speed(0.1) == pytest.approx(12.685, abs=0.1)
    assert car.accel_limits(20, 0) == pytest.approx((-15.10, 10.57), abs=0.1)
    assert car.accel_limits(10, 0.05) == pytest.approx((-11.31, 8.79), abs=0.1)

def test_bycicle_to_pointmass():
    pm_car = Bicycle.from_toml("data/vehicles/fs_car_bycicle.toml")
    pm_car.tire.n = 0
    pm_car.cg_height = 10e-6
    pm_car.aero_front = pm_car.drive_front = pm_car.brake_front = 1 - car.cg_to_front / car.wheelbase
    assert pm_car.corner_speed(0.05) == pytest.approx(19.095, abs=0.1)
    assert pm_car.corner_speed(0.1) == pytest.approx(12.761, abs=0.1)
    assert pm_car.accel_limits(20, 0) == pytest.approx((-19.872, 11.557), abs=0.1)
    assert pm_car.accel_limits(10, 0.05) == pytest.approx((-15.296, 13.850), abs=0.1)

def test_bycicle_lap_time():
    assert result.lap_time == pytest.approx(213.84, abs=0.1)
