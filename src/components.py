"""Vehicle parts. Constructor arguments match the keys in data/vehicles/*.toml."""

import math


class Tire:
    """Extend this for each tire model."""

    def peak_force(self, Fz):
        """Return the largest (Fx, Fy) available at vertical load Fz [N]."""
        raise NotImplementedError

    def force(self, slip_ratio, slip_angle, Fz):
        """Return (Fx, Fy) for a given slip [N]. Only slip-based models need it."""
        raise NotImplementedError


class FrictionTire(Tire):
    """Constant friction coefficients, no slip."""

    def __init__(self, mu_x, mu_y):
        self.mu_x = mu_x
        self.mu_y = mu_y

    def peak_force(self, Fz):
        Fx = self.mu_x * Fz
        Fy = self.mu_y * Fz
        return (Fx, Fy)

class LoadSensitiveTire(FrictionTire):
    """Friction coefficients that decrease with load."""

    def __init__(self, mu_x, mu_y, Fz_ref, n = 0.1):
        super().__init__(mu_x, mu_y)
        self.Fz_ref = Fz_ref
        self.n = n

    def peak_force(self, Fz):
        if Fz <= 0:
            return (0, 0)
        scale = (Fz / self.Fz_ref) ** (-self.n)
        Fx = self.mu_x * scale * Fz
        Fy = self.mu_y * scale * Fz
        return (Fx, Fy)


class Aero:
    """Constant drag and downforce coefficients. Override for ride-height maps, etc."""

    def __init__(self, CdA_m2, ClA_m2, rho_kgm3=1.2):
        self.CdA = CdA_m2
        self.ClA = ClA_m2       # positive pushes the car down
        self.rho = rho_kgm3

    def drag(self, v):
        """Drag force at speed v [N]."""
        return 0.5 * self.rho * self.CdA * v**2

    def downforce(self, v):
        """Downforce at speed v [N]."""
        return 0.5 * self.rho * self.ClA * v**2


class Powertrain:
    """Power-limited drive. Override for torque curves, gears, etc."""

    def __init__(self, P_max_W, v_max_mps, eta=1.0, F_max_N=math.inf):
        self.P_max = P_max_W
        self.v_max = v_max_mps
        self.eta = eta
        self.F_max = F_max_N    # low-speed force cap, optional

    def max_force(self, v):
        """Largest drive force at the wheels at speed v [N]."""
        F = self.eta * self.P_max / v if v > 0 else math.inf
        return min(F, self.F_max) if v <= self.v_max else 0
