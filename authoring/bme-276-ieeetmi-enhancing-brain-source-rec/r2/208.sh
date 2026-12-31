python3 - <<'PY'
from pathlib import Path
p=Path('unet.py');s=p.read_text().replace('        missing = norm < 1e-15\n        result[missing, centres[missing], 0] = .60','        missing = (norm < 1e-15) | (size < 1e-15)\n        result[missing] = 0\n        result[missing, centres[missing], 0] = .60')
p.write_text(s)
PY
python3 smoke.py
