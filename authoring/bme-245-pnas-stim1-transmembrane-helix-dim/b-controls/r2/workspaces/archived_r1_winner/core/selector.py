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
        p = self.model(trajectory)[:,0]
        reactive = mass.ravel()*p*(1-p)
        # Minimize a weighted sum of split deficit and squared Hellinger
        # loss. The multiplier on total mass sets the uncapped scale.
        score = reactive/(.115 + (p-.5)**2)**2
        stock = 4 + self.model.visits
        cap = 2.5*stock/stock.sum()
        active = np.ones(len(score),bool)
        remaining = 1.
        proposal = cap.copy()
        while True:
            scale = remaining/score[active].sum()
            full = active & (scale*score > cap)
            if not np.any(full):
                proposal[active] = scale*score[active]
                break
            remaining -= cap[full].sum()
            active[full] = False
        return proposal/bias
