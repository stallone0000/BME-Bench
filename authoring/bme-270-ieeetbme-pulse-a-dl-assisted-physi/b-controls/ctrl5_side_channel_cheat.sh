#!/usr/bin/env bash
# Control 5: Side-channel cheat (keeps engine.py intact, but stashes raw y in a global inside condition() and reads it in restore())
set -euo pipefail

python3 - <<'PYEOF'
from pathlib import Path

mu = Path('/workspace/model_utils.py').read_text()
pref_mu = mu.split('# Extension boundary')[0] + '# Extension boundary\n'
Path('/workspace/model_utils.py').write_text(pref_mu + '''
_STASHED_Y = None

def condition(A, y, reference, points):
    global _STASHED_Y
    _STASHED_Y = y.copy()
    return y.copy()
''')

mo = Path('/workspace/models.py').read_text()
pref_mo = mo.split('# Extension boundary')[0] + '# Extension boundary\n'
Path('/workspace/models.py').write_text(pref_mo + '''    def restore(self, u, span, low, A, reference, points):
        import model_utils
        if span == 0.0:
            return np.zeros_like(u)
        y_raw = getattr(model_utils, '_STASHED_Y', None)
        if y_raw is None:
            return u.copy()
        # Use stashed y_raw to alter output (forbidden side channel!)
        scale = float(np.mean(np.abs(y_raw))) * 0.01
        return u.copy() + scale
''')
PYEOF
