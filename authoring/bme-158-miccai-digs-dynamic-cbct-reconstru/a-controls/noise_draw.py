"""Resample photon noise, readout and defects on locked phantom trajectories."""
from pathlib import Path
import shutil,secrets
w=Path(__file__).resolve().parent
src=w.parents[2]/'tasks'/w.parent.name/'tests'
dst=w/'noise'
shutil.copytree(src,dst)
offset=secrets.randbelow(2**31-1)+1
(w/'noise.offset').write_text(str(offset)+'\n')
p=dst/'phantom_sim.py'
s=p.read_text().replace('    # 6. Apply exact physical acquisition law',f'    rng = np.random.RandomState(spec.seed + {offset})\n    # 6. Apply exact physical acquisition law')
assert s.count(str(offset))==1
p.write_text(s)
