from pathlib import Path
import os
s=Path('repair/v13.py').read_text()
s=s.replace('        self.positions =', '''        # Sharply localized fields lose more power under misregistration.
        # Estimate their relative curvature on both rings. A smooth field
        # with the same residual can instead reflect contact gain changes.
        rings = basis.reshape(-1, 2, 16)
        curvature = np.roll(rings, 1, 2) + np.roll(rings, -1, 2) - 2*rings
        self.roughness = min(1., np.sum(curvature**2)/np.sum(rings**2))
        self.positions =''')
s=s.replace('1.007 + min(0.080, 0.80 * np.sqrt(self.loss))','1.012 + min(0.085, self.roughness * np.sqrt(self.loss))')
s=s.replace('        goal = ', '''        # Bound the amplitude correction even on complete loss of fit.
        goal = ''')
(Path(os.environ['t'])/'solution/filters.py').write_text(s)
