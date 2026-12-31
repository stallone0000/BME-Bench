python3 - <<'PY'
from pathlib import Path
p=Path('unet.py');s=p.read_text()
ix=s.index('    def noise_range(')
s=s[:ix]+'''    def update_boundary(self, signal):
        if len(self.segments) != 2:
            return
        candidates = [i for i in (256, 288, 320, 352, 384) if i < self.events-200]
        losses = []
        alternatives = []
        for index in range(2):
            design = np.empty((self.events, self.channels, 5))
            design[..., :3] = signal * (self.gain[index]/self.profile)[None, :, None]
            design[..., 3:] = self.nuisance(index)
            weight = np.ones_like(self.y)
            for cutoff in (8., 6., 5., 4.6):
                _, _, residual = _linear_fit(design, weight, self.y)
                weight = _responsibility(residual, cutoff)
            losses.append(np.minimum(residual**2, 4.6**2).sum(axis=1))
            alternatives.append(weight)
        delta = np.cumsum(losses[0]-losses[1])
        boundary = min(candidates, key=lambda index: delta[index-1])
        old = self.segments[0].stop
        if old != boundary:
            self.segments = (slice(None, boundary), slice(boundary, None))
            affected = slice(min(old, boundary), max(old, boundary))
            self.weight[affected] = alternatives[int(boundary < old)][affected]

''' + s[ix:]
s=s.replace('            self.calibrate(fit)\n','            self.calibrate(fit)\n            if iteration in (3, 6):\n                self.update_boundary(fit[2])\n')
p.write_text(s)
PY
ls -la
