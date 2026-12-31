bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p=Path('cbct4d/reconstruct.py')
s=p.read_text()
s=s[:s.index('    ids, weights, _ = ffd.precompute_weights(tensor(anchor))')]+Path('/control/irls.inc').read_text()+s[s.index('\n\ndef reconstruct_scan('):]
p.write_text(s)
PY
