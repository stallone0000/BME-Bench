"""Independent reacquisitions on the same programmed scanner paths, with fresh lesions."""
from pathlib import Path
import secrets,shutil,sys
w=Path(__file__).resolve().parent
src=w.parents[2]/'tasks'/w.parent.name/'tests'
dst=w/'paired'
shutil.copytree(src,dst)
offset=int(sys.argv[1]) if len(sys.argv)>1 else secrets.randbelow(2**31-1)+1
(w/'paired.offset').write_text(str(offset)+'\n')
p=dst/'phantom_sim.py'
s=p.read_text().replace('        tumor_rel = [', f'        self.rng = np.random.RandomState(spec.seed + {offset})\n        tumor_rel = [')
s=s.replace('    # 4. Telemetry:',f'    rng = np.random.RandomState(spec.seed + {offset} + 1000)\n    # 4. Telemetry:')
assert s.count(str(offset))==2
p.write_text(s)
