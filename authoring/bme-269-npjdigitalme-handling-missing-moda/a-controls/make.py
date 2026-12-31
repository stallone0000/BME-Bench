from pathlib import Path
import os
t = Path(os.environ['t'])
src = (t/'environment/survival.py').read_text()
origin = '        raise NotImplementedError'
cal = Path('calibration.inc').read_text()
for name in ('oracle','adaptive_ridge','decoupled_or_static','strong_competent_baseline'):
    code = src.replace(origin,cal).replace('    raise NotImplementedError',Path(name+'.inc').read_text())
    path = t/'solution/solve.sh' if name=='oracle' else Path(name+'.sh')
    path.write_text("#!/bin/bash\nset -eu\ncd /workspace\ncat > survival.py <<'PY'\n"+code+"PY\n")
    path.chmod(0o755)
