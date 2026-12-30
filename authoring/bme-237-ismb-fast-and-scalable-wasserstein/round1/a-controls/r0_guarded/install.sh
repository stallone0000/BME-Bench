set -eu
python3 - <<'PY'
from pathlib import Path
s = Path("/controls/r0_winner/panel/ot.py").read_text()
s = s.replace('            step = cho_solve(cho_factor(system, check_finite=False), -gradient, check_finite=False)', '''            try:
                step = cho_solve(cho_factor(system, check_finite=False), -gradient, check_finite=False)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(system, -gradient, rcond=1e-12)[0]''')
s = s.replace('cap = np.minimum(6.0','cap = np.minimum(3.0')
s = s.replace('        return result\n','''        self.committed = np.maximum(getattr(self, "committed", 0.), result)
        return self.committed
''')
Path('panel/ot.py').write_text(s)
PY
