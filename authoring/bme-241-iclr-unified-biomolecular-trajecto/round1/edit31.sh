python3 - <<'PY'
from pathlib import Path
p=Path('recovery.py')
s=p.read_text().replace('range(17):','range(15):').replace('in (11, 14):','in (10, 13):').replace('iteration == 15:', 'iteration == 14:').replace('iteration >= 15:', 'iteration >= 14:')
p.write_text(s)
PY
