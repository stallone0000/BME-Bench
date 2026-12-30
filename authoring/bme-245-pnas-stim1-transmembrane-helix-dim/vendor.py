from pathlib import Path
import re, shutil
a=Path(__file__).resolve().parent
r=a/'upstream-repo'/'aimmd'
t=a.parents[1]/'tasks'/a.name/'environment'/'core'
shutil.copyfile(r.parent/'LICENSE', t/'LICENSE')
def lines(path,*spans):
    f=(r/(path+'.py')).read_text().splitlines(True)
    s=''.join(''.join(f[i-1:j]) for i,j in spans)
    return re.sub('aimmd','this library',s,flags=re.I).replace('this library.', 'this library.').replace('This file is part of this library','Modified array-only edition, 2026-12-30')
(t/'__init__.py').write_text(lines('base/__init__',(1,22)))
(t/'trainset.py').write_text(lines('base/trainset',(1,None)))
model=lines('base/rcmodel',(1,16),(18,19),(24,24),(29,32),(75,101),(150,156),(202,205),(209,239),(252,270),(275,294))

model=model.replace('                                 )\n    def __call__','                                 )\n\n    def __call__')
(t/'rcmodel.py').write_text(model+'''
# === EXTENSION ===
class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        """Fit one landscape. Return interior equilibrium mass."""
        n, m = exposure.shape
        self.logits = np.zeros(n*m)
        return np.full((n-2, m), 1/((n-2)*m))

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
''')
s=lines('ops/selector',(1,14),(20,20),(22,22),(29,33),(64,65),(67,70),(74,74),(75,76),(82,82),(110,132),(187,194),(203,204))

(t/'selector.py').write_text(s.replace('(ShootingPointSelector)','')+'''
# === EXTENSION ===
class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        """Return multiplicative weights in trajectory order."""
        return np.ones_like(bias)
''')
p=t/'rcmodel.py'
s=p.read_text().replace('        return self._p_multinom(log_prob)','        raise ValueError("binary only")')
s=s[:s.index('        return self._z_sel_multinom')]+'        raise ValueError("binary only")\n\n\n'+s[s.index('# === EXTENSION'):]
s=s.replace('        For n_out > 1 see method `self._z_sel_multinom`.\n','')
p.write_text(s)
