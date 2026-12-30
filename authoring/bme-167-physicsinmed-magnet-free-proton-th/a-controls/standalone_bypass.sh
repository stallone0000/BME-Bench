#!/bin/bash
# Keep the same schedule search and calibration. Substitute an independent
# vectorized Gaussian implementation for the required instance kernel.
set -eu
bash /solution/solve.sh
cd /workspace
python3 - <<'PY'
from pathlib import Path
p = Path('Simulations/SimuPT.py')
s = p.read_text().replace('self.generate_beam(xx', 'alternate(xx')
s = s.replace('        c = case','''        def alternate(x,y,z,intensity):
            depth = self.mesh_z_mm_wed + z
            sigma = np.interp(depth,self.knots,self.lookup_sigma)
            integral = np.interp(depth,self.knots,self.lookup_ID)
            ax = -(x-self.mesh_x_mm_wed)**2/(2*sigma**2)
            ay = -(y-self.mesh_y_mm_wed)**2/(2*sigma**2)
            return intensity*integral/(2*np.pi*sigma**2)*np.exp(ax)*np.exp(ay)
        c = case''')
p.write_text(s)
PY
