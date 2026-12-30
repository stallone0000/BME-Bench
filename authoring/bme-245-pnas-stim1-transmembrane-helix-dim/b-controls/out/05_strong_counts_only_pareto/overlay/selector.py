# Modified array-only edition, 2026-12-30
#
# this library is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# this library is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this library. If not, see <https://www.gnu.org/licenses/>.
import logging
import numpy as np

logger = logging.getLogger(__name__)


class RCModelSelector:
    def __init__(self, model,
                 states=None, distribution='lorentzian',
                 scale=1.):
        """Initialize a RCModelSelector."""
        super(RCModelSelector, self).__init__()
        self.model = model
        self.states = states
        self.distribution = distribution
        self.scale = scale

    @property
    def distribution(self):
        """Return the name of the shooting point selection distribution."""
        return self._distribution

    @distribution.setter
    def distribution(self, val):
        if val == 'gaussian':
            self._f_sel = lambda z: self._gaussian(z)
            self._distribution = val
        elif val == 'lorentzian':
            self._f_sel = lambda z: self._lorentzian(z)
            self._distribution = val
        else:
            raise ValueError('Distribution must be one of: '
                             + '"gaussian" or "lorentzian"')

    def _lorentzian(self, z):
        return self.scale / (self.scale**2 + z**2)

    def _gaussian(self, z):
        return np.exp(-z**2/self.scale)

    def _biases(self, trajectory):
        z_sels = self.model.z_sel(trajectory)
        any_nan = np.any(np.isnan(z_sels))
        if any_nan:
            logger.warning('The model predicts NaNs. '
                           'We used np.nan_to_num to proceed')
            z_sels = np.nan_to_num(z_sels)
        ret = self._f_sel(z_sels)
        return ret


# === EXTENSION ===

class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        z = self.model.z_sel(trajectory)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        mu = np.maximum(mass.ravel(), 1e-15)
        rho = mu * p * (1.0 - p)
        rho /= rho.sum()
        w = (p - 0.5) ** 2
        best_m = 1e9
        best_s = rho
        for nu in np.geomspace(0.02, 0.30, 35):
            s = rho / (nu + w) ** 2
            s /= s.sum()
            conc = np.sqrt(np.sum(s * w))
            cov = np.sqrt(0.5 * np.sum((np.sqrt(s) - np.sqrt(rho)) ** 2))
            m = max(conc / 0.332, cov / 0.334)
            if m < best_m:
                best_m = m
                best_s = s
        return np.maximum(best_s / np.maximum(bias, 1e-30), 1e-15)
