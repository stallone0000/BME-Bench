"""Complex, unbatched port of the discrete reverse operator."""
from types import SimpleNamespace
import numpy as np
from utils import fft, ifft, phase_field, orthogonal_csm
from src.calibrate import CalibrateRSC


def field(a, shape, real=False):
    dtype = np.float64 if real else np.complex128
    if type(a) != np.ndarray or a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
        raise ValueError("bad numerical field")
    return a.copy()


class Flow:
    def __init__(self, scan):
        self.scan = scan
        self.cal = CalibrateRSC(scan.data, scan.nacs)
        self.csm = field(self.cal.maps(scan), scan.data.shape)
        if np.max(abs(np.sum(abs(self.csm)**2, axis=0)-1)) > 1e-7:
            raise ValueError("receiver normalization")
        self.model = Reverse(scan, self.csm.copy(), self.cal)
        self.discrete_sigmas = np.exp(np.linspace(np.log(.005), np.log(.12), 56))
        self.eta = .36

    def discretize(self, x, timestep):
        scan = self.scan
        sigma = self.discrete_sigmas[timestep]
        adjacent_sigma = 0 if timestep == 0 else self.discrete_sigmas[timestep-1]
        G = np.sqrt(sigma**2 - adjacent_sigma**2)
        grad, pose = self.model.condition(x.copy(), timestep, sigma, G**2)
        grad = field(grad, x.shape)
        pose = field(pose, scan.monitor.shape, True)
        if np.any(pose[0]) or (abs(pose) > [3., 3., np.pi]).any():
            raise ValueError("shot limits")
        atb = scan.data * phase_field(scan.labels, pose).conj()
        meas_grad = ifft(fft(x) * (scan.labels >= 0) - atb)
        f = self.eta / 2 * self.cal.normal(x)
        condition = grad - (2 / G**2) * meas_grad
        VU_condition = orthogonal_csm(self.csm, condition)
        VU_condition = orthogonal_csm(self.csm, VU_condition)
        rev_f = f - G**2 * VU_condition * 0.5
        x_mean = x - rev_f
        if not np.isfinite(x_mean).all() or np.max(abs(x_mean)) > 4:
            raise ValueError("unstable iterate")
        return x_mean, pose

    def run(self):
        x = np.zeros_like(self.scan.data)
        for i in reversed(range(len(self.discrete_sigmas))):
            x, pose = self.discretize(x, i)
        return x, pose


def reconstruct(**arrays):
    scan = SimpleNamespace(**arrays)
    scan.nacs = int(scan.nacs)
    scan.noise = float(scan.noise)
    for a in vars(scan).values():
        if isinstance(a, np.ndarray):
            a.setflags(write=False)
    return Flow(scan).run()


# EDIT BELOW
class Reverse:
    def __init__(self, scan, csm, calibration):
        self.scan = scan
        self.csm = csm
        self.calibration = calibration

    def condition(self, x, timestep, sigma, variance):
        """Return a complex score field and real shot parameters."""
        return np.zeros_like(x), self.scan.monitor.copy()
