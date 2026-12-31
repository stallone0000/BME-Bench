python3 - <<'PY'
from pathlib import Path
p=Path('unet.py')
s=p.read_text().replace('        self.fractions = None','        self.fractions = None\n        self.width_range = None')
s=s.replace('def search(self, physical, assignment=False):','def search(self, physical, assignment=False, marginal=False):')
s=s.replace('        nw = len(self.widths)\n','        nw = len(self.widths)\n        width_costs = np.empty((self.events, self.sites, nw), dtype=np.float32)\n        cov = _signal_covariance(physical).astype(np.float32) if self.fractions is not None else None\n',1)
s=s.replace('                cov = _signal_covariance(physical).astype(np.float32)\n','')
s=s.replace('            best_width = loss.argmin(axis=-1)\n            costs[rows] = np.take_along_axis(loss, best_width[..., None], axis=-1)[..., 0]', '''            width_costs[rows] = loss
            if self.width_range is not None:
                loss = loss + self.width_penalty(self.widths)
            best_width = loss.argmin(axis=-1)
            minimum = np.take_along_axis(loss, best_width[..., None], axis=-1)[..., 0]
            if marginal:
                mass = np.sum(np.exp(-.5*(loss-minimum[..., None])), axis=-1)
                costs[rows] = minimum - 2*np.log(mass)
            else:
                costs[rows] = minimum''')
s=s.replace('        return centre, self.widths[widths[np.arange(self.events), centre]], costs','        return centre, self.widths[widths[np.arange(self.events), centre]], costs, width_costs')
s=s.replace('def calibrate(self, fit, iteration):','def calibrate(self, fit):')
start=s.index('    def run(self):')
end=s.index('\n\ndef _signal_covariance',start)
s=s[:start]+'''    def width_penalty(self, width):
        lo, hi = self.width_range
        distance = np.maximum(np.maximum(lo-width, width-hi), 0)
        return -2*np.log(.035 + .965*np.exp(-.5*(distance/1.35)**2))

    def estimate_width_range(self, curve):
        likelihood = np.exp(-.5*(curve-curve.min(axis=1, keepdims=True)))
        likelihood /= likelihood.sum(axis=1, keepdims=True)
        # Infer the support of a uniform width population, allowing soft edges
        # for uncertainty in the profiled likelihood and the coarse grid.
        candidates = [(lo, hi) for lo in np.arange(10., 23.) for hi in np.arange(lo+5., 31.)]
        values = []
        for interval in candidates:
            self.width_range = interval
            prior = np.exp(-.5*self.width_penalty(self.widths))
            prior[[0, -1]] *= .65
            score = likelihood @ (prior/prior.sum())
            values.append(np.log(score).sum() + .22*(interval[1]-interval[0]))
        self.width_range = candidates[np.argmax(values)]

    def posterior(self, centres, costs):
        # Balance soft centre occupancies with the known bounds. Keep the
        # globally assigned centre in the posterior even when it is locally
        # less likely.
        count = min(9, self.sites)
        shifted = costs - costs.min(axis=1, keepdims=True)
        probability = np.exp(-.5*np.minimum(shifted/1.15, 90))
        factor = np.ones(self.sites)
        if self.sites <= self.events <= 2*self.sites:
            for _ in range(90):
                weighted = probability * factor
                occupancy = (weighted / weighted.sum(axis=1, keepdims=True)).sum(axis=0)
                factor *= np.clip(occupancy, 1, 2) / np.maximum(occupancy, 1e-30)
                factor = np.clip(factor, 1e-12, 1e12)
        probability *= factor
        row = np.arange(self.events)
        probability /= probability.sum(axis=1, keepdims=True)
        probability *= .68
        probability[row, centres] += .32
        alternatives = np.argpartition(probability, -count, axis=1)[:, -count:]
        mass = np.take_along_axis(probability, alternatives, axis=1)
        mass /= mass.sum(axis=1, keepdims=True)

        result = np.zeros((self.events, self.sites, 3))
        base = self.bank[0] + self.blend*(self.bank[1]-self.bank[0])
        base = base.reshape(self.sites, len(self.widths), self.channels, 3)
        fine = np.linspace(10., 30., 21)
        locations = np.minimum((fine-10).astype(int)//2, len(self.widths)-3)
        fraction = (fine-self.widths[locations])/2
        interpolation = np.stack(((fraction-1)*(fraction-2)/2, fraction*(2-fraction),
                                  fraction*(fraction-1)/2), axis=-1)
        for column in range(count):
            chosen = alternatives[:, column]
            if mass[:, column].max() < .007:
                continue
            coarse = base[chosen]
            field = sum(coarse[:, locations+k] * interpolation[None, :, k, None, None] for k in range(3))
            design = np.empty((*field.shape[:-1], 5))
            for index, rows in enumerate(self.segments):
                design[rows, ..., :3] = field[rows] * (self.gain[index]/self.profile)[None, None, :, None]
                design[rows, ..., 3:] = self.nuisance(index)
            weight = np.broadcast_to(self.weight[:, None], design.shape[:-1])
            data = np.broadcast_to(self.y[:, None], design.shape[:-1])
            inverse, coeff, residual = _linear_fit(design, weight, data)
            error = np.sum(weight*residual**2, axis=-1)
            norm = np.linalg.norm(coeff[..., :3], axis=-1)*self.scale[:, None]
            unit = coeff[..., :3] / np.maximum(np.linalg.norm(coeff[..., :3], axis=-1, keepdims=True), 1e-12)
            norm_error = self.scale[:, None]*np.sqrt(np.maximum(
                np.einsum('bwi,bwij,bwj->bw', unit, inverse[..., :3, :3], unit), 1e-16))
            error += np.maximum(np.maximum(.60-norm, norm-1.60), 0)**2 / (norm_error**2 + .025**2)
            clean = np.einsum('bwmc,bwc->bwm', field, coeff[..., :3])
            noise_fraction = 1 / np.maximum(clean.std(axis=-1), 1e-8)
            if self.fractions is not None:
                lo, hi = self.fractions
                outside = np.maximum(np.maximum(lo-noise_fraction, noise_fraction-hi), 0)
                error += (outside / .018)**2
            if self.width_range is not None:
                error += self.width_penalty(fine)
            error -= error.min(axis=1, keepdims=True)
            posterior = np.exp(-.5*error/1.15)
            posterior /= posterior.sum(axis=1, keepdims=True)
            moment = unit*np.clip(norm, .6, 1.6)[..., None]
            kernel = np.exp(-self.distance[chosen, None, :] / (2*fine[None, :, None]**2))
            kernel /= np.linalg.norm(kernel, axis=-1, keepdims=True)
            result += mass[:, column, None, None] * (kernel.transpose(0, 2, 1) @ (posterior[..., None]*moment))
        return result

    def run(self):
        # Begin with forgiving residual weights while the sensor calibration
        # and the spatial location are still uncertain.
        for iteration in range(15):
            physical = self.bank[0] + self.blend*(self.bank[1]-self.bank[0])
            centres, widths, _, curves = self.search(physical, assignment=iteration >= 8)
            cutoff = max(3.85, 5.5 - .23*iteration)
            fit = self.fit(centres, widths, 3, cutoff)
            self.calibrate(fit)
            if iteration >= 4:
                self.noise_range(fit[2], fit[6])
            if iteration in (9, 13) and self.events >= self.sites:
                self.estimate_width_range(curves[np.arange(self.events), centres])

        physical = self.bank[0] + self.blend*(self.bank[1]-self.bank[0])
        centres, widths, costs, _ = self.search(physical, assignment=True, marginal=True)
        self.fit(centres, widths, 5, 3.8)
        centres, widths, costs, _ = self.search(physical, assignment=True, marginal=True)
        result = self.posterior(centres, costs)
        direction = result.sum(axis=1)
        size = np.linalg.norm(direction, axis=1)
        direction /= np.maximum(size[:, None], 1e-15)
        result = np.maximum(np.einsum('bnc,bc->bn', result, direction), 0)[..., None]*direction[:, None]
        norm = np.linalg.norm(result, axis=(1, 2))
        result *= (np.clip(norm, .12, 1.65) / np.maximum(norm, 1e-15))[:, None, None]
        missing = norm < 1e-15
        result[missing, centres[missing], 0] = .60
        return result
''' + s[end:]
# Let the same linear solver operate over both events and width candidates.
s=s.replace('design.transpose(0, 2, 1) * weight[:, None, :]','design.swapaxes(-1, -2) * weight[..., None, :]')
s=s.replace('normal[:, diagonal, diagonal]', 'normal[..., diagonal, diagonal]')
p.write_text(s)
PY
sed -i 's/def monitor(fit,i):/def monitor(fit):\n  i=getattr(monitor,"i",0);monitor.i=i+1/;s/original(fit,i)/original(fit)/;s/print(\x27fracs\x27,rec.fractions,/print(\x27fracs\x27,rec.fractions,rec.width_range,/' /tmp/check_eeg.py
python3 smoke.py
