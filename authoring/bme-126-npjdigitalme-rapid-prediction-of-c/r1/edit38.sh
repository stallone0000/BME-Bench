python3 - <<'PY'
from pathlib import Path
p=Path("activation_fit.py")
s=p.read_text().replace('Deflections(picks, 0.13, p, dropout)','Deflections(picks, 0.20, p, dropout)')
s=s.replace('    return int(sources[0]), fitted ** -2, ranks','    return int(sources[0]), np.clip(fitted ** -2, 0.1, 2.0), ranks')
p.write_text(s)
PY
ls -la
python3 - <<'PY'
from pathlib import Path
for name in ("predict.py", "integral_transform.py"):
    p=Path(name)
    assert p.read_bytes().count(b'# EDIT BELOW\\n') == 1
PY
