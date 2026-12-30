#!/bin/bash
# Joint rigid packet and residual fields with slice history correction.
# First-order additive field approximation. Smooth independent receive
# fields absorb intensity modulation in this brightness-constancy model.
set -eu
mkdir /tmp/linear
cp /controls/strong_competent_baseline/{solve.sh,refine.py,interp.cpp} /tmp/linear/
python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/linear/interp.cpp')
s=p.read_text()
s=s[:s.index('            int corner')] + '''
            for(int d=0;d<3;d++) g[d]=field[d*N+l];
''' + s[s.index('            for(int d=0;d<3;d++) p[d]='):]
s=s[:s.index('            int left=')]+'''            double density=1;
''' + s[s.index('            double bias='):]
s=s[:s.index('            double mass=')] + '''            for(int d=0;d<3;d++){
                grad[d]*=gain*w/h[d];
                df[d*N+l]+=grad[d];
            }
            for(int j=0;j<3;j++){
                double b=grad[j];
''' + s[s.index('                dr[j]+=b;'):]
p.write_text(s)
p=Path('/tmp/linear/refine.py')
s=p.read_text().replace('1/np.sqrt(.001 + .10*k[...,0]**2 + penalty[5])','1/np.sqrt(.0006+penalty[5])').replace('13**2*k2','9**2*k2')
p.write_text(s)
PY
bash /tmp/linear/solve.sh
