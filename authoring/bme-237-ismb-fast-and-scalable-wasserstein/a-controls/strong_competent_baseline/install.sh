set -eu
# Estimate capture and optical drift on each matched untreated aliquot using
# the full Fisher fit. Condition on those estimates for the kinetic refit.
python3 - <<'PY'
from pathlib import Path
s=Path('/solution/fit.py').read_text()
s=s.replace('self.center,np.zeros_like(init)','self.center,init')
s=s.replace('        j[:,:,sl] = (mix @ extra[:,:d].reshape(g,d,-1)).reshape(g,-1,5)','        # Reference calibration is fixed for the conditional fit.')
i=s.index('        for side in range(2):')
s=s[:i]+s[s.index('    return cost,info,score',i):]
s=s.replace('iterations = [10,7,6,5,5]', 'iterations = [14,9,8,7,7]')
Path('panel/ot.py').write_text(s)
PY
