"""Vehicle models. SI units everywhere."""

try:
    import tomllib
except ModuleNotFoundError:     # Python < 3.11
    import tomli as tomllib

import numpy as np

from src.components import Aero, FrictionTire, LoadSensitiveTire, Powertrain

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

    tire_class = LoadSensitiveTire

    def __init__(self, *args, wheelbase, cg_to_front, cg_height,
                 yaw_inertia=None, aero_front, drive_front,
                 brake_front, **kwargs):
        super().__init__(*args, **kwargs)
        self.wheelbase = wheelbase          # m
        self.cg_to_front = cg_to_front      # m, from the CG to the front axle
        self.cg_height = cg_height          # m
        self.yaw_inertia = yaw_inertia      # kg m^2, only for derivatives()
        self.aero_front = aero_front          # fraction of the aero on the front axle
        self.drive_front = drive_front      # fraction of the drive on the front axle
        self.brake_front = brake_front      # fraction of the braking on the front axle

    def axle_loads(self, v, ax):
        """Return the vertical loads (Fz_front, Fz_rear) [N]."""

        Fz_aero = self.aero.downforce(v)
        Fz_load_transfer = self.mass * ax * self.cg_height / self.wheelbase

        Fz_front = self.mass * G * (self.wheelbase - self.cg_to_front) / self.wheelbase + self.aero_front * Fz_aero - Fz_load_transfer
        Fz_rear = self.mass * G * self.cg_to_front / self.wheelbase + (1 - self.aero_front) * Fz_aero + Fz_load_transfer

        return (Fz_front, Fz_rear)

    def lateral_loads(self, v, k):
        """Return the lateral force (Fy_front, Fy_rear) [N]."""

        Fy = self.mass * v**2 * abs(k)

        Fy_front = Fy * (self.wheelbase - self.cg_to_front) / self.wheelbase
        Fy_rear = Fy * self.cg_to_front / self.wheelbase
        return (Fy_front, Fy_rear)

    def longitudinal_loads(self, v, ax):
        """Return the longitudinal force (Fx_front, Fx_rear) [N]."""

        F_res = self.aero.drag(v) + self.crr * (self.mass * G + self.aero.downforce(v))
        Fx = self.mass * ax + F_res

        if Fx > 0:
            #Driving
            Fx_front = Fx * self.drive_front
            Fx_rear = Fx * (1 - self.drive_front)
        else:
            #Braking
            Fx_front = Fx * self.brake_front
            Fx_rear = Fx * (1 - self.brake_front)

        return (Fx_front, Fx_rear)

    def tire_usage(self, v, ax, k):
        """Return the fraction of the peak tire force used at each axle."""

        Fz_front, Fz_rear = self.axle_loads(v, ax)
        Fy_front, Fy_rear = self.lateral_loads(v, k)
        Fx_front, Fx_rear = self.longitudinal_loads(v, ax)

        Fx_peak_front, Fy_peak_front = self.tire.peak_force(Fz_front)
        Fx_peak_rear, Fy_peak_rear = self.tire.peak_force(Fz_rear)

        if Fz_front <= 0:
            usage_front = np.inf
        else:
            usage_front = np.sqrt((Fx_front / Fx_peak_front)**2 + (Fy_front / Fy_peak_front)**2)

        if Fz_rear <= 0:
            usage_rear = np.inf
        else:
            usage_rear = np.sqrt((Fx_rear / Fx_peak_rear)**2 + (Fy_rear / Fy_peak_rear)**2)

        return (usage_front, usage_rear)

    def corner_speed(self, kappa, N = 40):
        # lateral balance: m v^2 |kappa| = peak Fy_front + peak Fy_rear
        # with Fz_front = m g (b - a) / L + aero_front * downforce(v) + load_transfer
        #      Fz_rear = m g a / L + (1 - aero_front) * downforce(v) - load_transfer
        # and the peaks from the tire model
        # solve iteratively for v, since downforce depends on v

        ax = 0.0
        usage_front, usage_rear = self.tire_usage(self.powertrain.v_max, ax, kappa)
        if usage_front <= 1 and usage_rear <= 1:
            return self.powertrain.v_max
        
        v_low, v_high = 0.0, self.powertrain.v_max

        for _ in range(N):
            v_mid = (v_low + v_high) / 2
            usage_front, usage_rear = self.tire_usage(v_mid, ax, kappa)

            if usage_front <= 1 and usage_rear <= 1:
                v_low = v_mid
            else:
                v_high = v_mid

        return v_low

    def accel_limits(self, v, kappa, N = 40, K = 1e3):
        # 1. Fz_front, Fz_rear from axle_loads()
        # 2. Fy_front, Fy_rear from lateral_loads()
        # 3. Fx_front, Fx_rear from longitudinal_loads()
        # 4. peak forces from tire model
        # 5. return net (ax_min, ax_max) = (Fx_total - F_res) / m

        F_res = self.aero.drag(v) + self.crr * (self.mass * G + self.aero.downforce(v))

        ax_coast = - F_res / self.mass
        usage_front, usage_rear = self.tire_usage(v, ax_coast, kappa)
        if usage_front > 1 or usage_rear > 1:
            return (ax_coast, ax_coast)

        ax_min_high = ax_coast
        ax_max_low = ax_coast

        engine_ax_max = (self.powertrain.max_force(v) - F_res) / self.mass

        Fz_front_0, Fz_rear_0 = self.axle_loads(v, 0)
        if self.cg_height != 0:
            front_lift_ax_max = Fz_front_0 * self.wheelbase / (self.cg_height * self.mass)
            rear_lift_ax_max = - Fz_rear_0 * self.wheelbase / (self.cg_height * self.mass)
        else:
            front_lift_ax_max = engine_ax_max
            rear_lift_ax_max = -engine_ax_max

        ax_max_high = min(engine_ax_max, front_lift_ax_max)
        ax_min_low = rear_lift_ax_max

        for _ in range(N):
            ax_max_mid = (ax_max_low + ax_max_high) / 2
            usage_front, usage_rear = self.tire_usage(v, ax_max_mid, kappa)

            if usage_front <= 1 and usage_rear <= 1:
                ax_max_low = ax_max_mid
            else:
                ax_max_high = ax_max_mid

            ax_min_mid = (ax_min_low + ax_min_high) / 2
            usage_front, usage_rear = self.tire_usage(v, ax_min_mid, kappa)

            if usage_front <= 1 and usage_rear <= 1:
                ax_min_high = ax_min_mid
            else:
                ax_min_low = ax_min_mid

        return (ax_min_high, ax_max_low)
