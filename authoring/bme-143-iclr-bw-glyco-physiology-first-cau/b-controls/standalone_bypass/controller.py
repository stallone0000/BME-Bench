"""Simulated infusion controller."""
from dataclasses import dataclass
from observer import Observer
from physiology import PhysioParams, kinetics, physio_step_rk2


@dataclass(frozen=True)
class ControllerInput:
    cgm: float
    sample_time: float
    announced_carbs_g: float
    step_idx: int


class Controller:
    def __init__(self, bw, tdi, cr, basal_rate, tau_i, tau_int, tau_m):
        self.phys = PhysioParams.from_clinical(
            tdi=tdi, cr=cr, cf=1800/tdi, bw=bw, basal_rate=basal_rate)
        self.phys.tau_i = tau_i
        self.phys.tau_int = tau_int
        self.phys.tau_m = tau_m
        self.observer = Observer(self.phys)
        self._prev_u_rate = self.phys.u_basal

    def act(self, inp):
        dt = inp.sample_time
        estimates = self.observer.step(
            cgm=inp.cgm, prev_u_rate=self._prev_u_rate,
            dt=dt, announced_carbs_g=inp.announced_carbs_g,
            step_idx=inp.step_idx)
        plasma, basal60, suspend120 = estimates
        rate = float(self.infuse(inp, (plasma, basal60, suspend120)))
        self._prev_u_rate = rate
        return float(plasma), float(basal60), float(suspend120), rate

    # BEGIN implementation
    def infuse(self, inp, estimates):
        # Pure PID bypass ignoring physiological ODE state
        g, h, q = estimates
        f = self.phys.isf_0
        u_max = 48.0 / (5.0 * f)
        err = (0.5 * g + 0.5 * h) - 125.0
        u = self.phys.u_basal + (0.0025 * err) / f
        if inp.announced_carbs_g > 0.0:
            u += (inp.announced_carbs_g * self.phys.k_carb) / (15.0 * f)
        # Slew cap
        max_du = 1.5 / (5.0 * f)
        u = max(self._prev_u_rate - max_du, min(self._prev_u_rate + max_du, u))
        return max(0.0, min(u_max, u))
