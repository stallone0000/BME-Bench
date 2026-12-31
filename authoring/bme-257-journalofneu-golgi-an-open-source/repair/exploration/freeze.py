from pathlib import Path
from hashlib import sha256
from audit import a, t, evidence, lim
# Double replication without changing the drawing law or any existing preparation.
p=t/'tests/verifier.py'
s=p.read_text().replace('12-regime x 6-preparation','12-regime x 12-preparation').replace('n_preps = 6','n_preps = 12')
assert s.count("n_preps = 12")==1
tmp=p.with_suffix('.tmp')
tmp.write_text(s)
tmp.replace(p)
for p in [t/'environment/CONTRACT.md',t/'tests/hidden_phantoms.py']:
    s=p.read_text().replace('with six independently generated','with twelve independently generated')
    for before,after in zip('00364 004335 01085 01368 00188 00214 00118 00180 01290'.split(),'00360 00430 01110 01350 00193 00219 00120 00179 01315'.split()):
        assert s.count("0."+before)==1
        s=s.replace("0."+before,"0."+after)
    p.write_text(s)
holdout=int(sha256((a/'seed_spec.json').read_bytes()).hexdigest()[:8],16)
(evidence/'independent-seed.txt').write_text(str(holdout)+'\n')
