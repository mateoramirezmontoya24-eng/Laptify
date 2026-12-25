"""Vehicle models. SI units everywhere."""

try:
    import tomllib
except ModuleNotFoundError:     # Python < 3.11
    import tomli as tomllib

import numpy as np

from src.components import Aero, FrictionTire, Powertrain

G = 9.81  # m/s^2

class Vehicle:
    """Extend this for each model.

    A model can implement either interface, or both:
      - limits: `corner_speed()` and `accel_limits()`, for quasi-steady solvers
      - dynamics: `derivatives()`, for transient solvers
    """

    # parts built by from_toml(); override to use another tire, aero, etc.
    tire_class = FrictionTire
    aero_class = Aero
    powertrain_class = Powertrain

    # names of the entries in `state` and `control`, for transient models
    state_names = ()
    control_names = ()

    def __init__(self, mass, tire, aero, powertrain, crr=0.0,
                 drive_fraction=1.0, brake_fraction=1.0, name=""):
        self.mass = mass
        self.tire = tire
        self.aero = aero
        self.powertrain = powertrain
        self.crr = crr                          # rolling resistance coefficient
        self.drive_fraction = drive_fraction    # share of the load on driven tires
        self.brake_fraction = brake_fraction    # share of the load on braked tires
        self.name = name

    @classmethod
    def from_toml(cls, path):
        """Build the vehicle from a file in data/vehicles.

        An optional [chassis] table holds the extra arguments of a subclass.
        """
        with open(path, "rb") as f:
            data = tomllib.load(f)
        return cls(
            mass=data["mass_kg"],
            tire=cls.tire_class(**data["tire"]),
            aero=cls.aero_class(**data["aero"]),
            powertrain=cls.powertrain_class(**data["powertrain"]),
            crr=data["crr"],
            drive_fraction=data["drive_fraction"],
            brake_fraction=data["brake_fraction"],
            name=data["name"],
            **data.get("chassis", {}),
        )

    # --- limits ---

    def corner_speed(self, kappa):
        """Highest steady speed at curvature kappa, capped at v_max [m/s]."""
        raise NotImplementedError

    def accel_limits(self, v, kappa):
        """Return net (ax_min, ax_max) at speed v and curvature kappa [m/s^2].

        Drag and rolling resistance are included; ax_min < 0 is full braking.
        """
        raise NotImplementedError

    # --- dynamics ---

    def derivatives(self, state, control, kappa):
        """Return d(state)/dt."""
        raise NotImplementedError


class PointMass(Vehicle):
    """All the load on a single tire, limited by a friction ellipse."""

    def corner_speed(self, kappa):
        # lateral balance: m v^2 |kappa| = peak Fy(m g + downforce(v))
        den = self.mass * abs(kappa) - self.aero.downforce(1) * self.tire.mu_y
        if den <= 0:
            return self.powertrain.v_max
        v = (self.tire.mu_y * self.mass * G / den) ** 0.5
        return min(v, self.powertrain.v_max)

    def accel_limits(self, v, kappa):
        # 1. Fz = m g + downforce(v)
        # 2. Fy = m v^2 kappa, and the Fx left over in the friction ellipse
        # 3. drive: min(tire * drive_fraction, powertrain); brake: tire * brake_fraction
        # 4. subtract drag and rolling resistance, divide by m
        Fz = self.mass * G + self.aero.downforce(v)
        Fy = self.mass * v**2 * abs(kappa)
        Fx_peak, Fy_peak = self.tire.peak_force(Fz)
        Fx = Fx_peak*np.sqrt(1 - min(Fy**2 / Fy_peak**2, 1))
        F_drive = min(Fx * self.drive_fraction, self.powertrain.max_force(v))
        F_brake = Fx * self.brake_fraction
        F_Res = self.aero.drag(v) + self.crr * Fz
        ax_max = (F_drive - F_Res) / self.mass
        ax_min = (-F_brake - F_Res) / self.mass
        return (ax_min, ax_max)


class Bicycle(Vehicle):
    """Front and rear axles, with longitudinal load transfer."""

    def __init__(self, *args, wheelbase, cg_to_front, cg_height, yaw_inertia=None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.wheelbase = wheelbase          # m
        self.cg_to_front = cg_to_front      # m, from the CG to the front axle
        self.cg_height = cg_height          # m
        self.yaw_inertia = yaw_inertia      # kg m^2, only for derivatives()

    def axle_loads(self, v, ax):
        """Return the vertical loads (Fz_front, Fz_rear) [N]."""
        raise NotImplementedError

    def corner_speed(self, kappa):
        # both axles must balance the lateral force and the yaw moment
        raise NotImplementedError

    def accel_limits(self, v, kappa):
        # like PointMass but per axle; iterate, since ax changes axle_loads()
        raise NotImplementedError
