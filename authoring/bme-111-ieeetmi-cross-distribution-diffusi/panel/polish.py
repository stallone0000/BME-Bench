from pathlib import Path
import shutil
p=Path('p12')
shutil.copytree('original',p,dirs_exist_ok=True)
f=p/'recover.py'
s=f.read_text().replace('    out = smooth(self.material','''    if stage == 3 and not follow:
        # Restart the material fit on homogeneous plateaus inferred from
        # the histogram. Keep only refinements that reduce the objective.
        from scipy.ndimage import gaussian_filter1d
        z = self.material
        hist, edges = np.histogram(z[support], bins=1000, range=(0.,2.5))
        density = gaussian_filter1d(hist.astype(float), 2.)
        peaks = np.flatnonzero((density[1:-1] > density[:-2]) &
                               (density[1:-1] >= density[2:]) &
                               (density[1:-1] > 1.)) + 1
        if len(peaks):
            centers = edges[peaks]+.00125
            key = z + .22*(z[::-1]-z)*support[::-1]
            near = centers[np.abs(key[...,None]-centers).argmin(-1)]
            trial = res.x.copy()
            trial[:k] = np.where(support & (abs(near-z)<.21), near, z).ravel()
            alt = minimize(objective,trial,jac=True,method='L-BFGS-B',
                           options={'maxiter':125, 'ftol':1.e-10})
            self.material = unpack(min((res,alt),key=lambda r:r.fun).x)*support
    out = smooth(self.material''').replace('3, 0, 1.5','3, 0, .9').replace('det.b,0,1.5','det.b,0,.9')
f.write_text(s)
