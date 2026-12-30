from pathlib import Path
import sys
for f in ['environment/CONTRACT.md','tests/check.py']:
    path=Path(sys.argv[1])/f
    s=path.read_text()
    for old,new in [("0.05311","0.0536"),("0.0521","0.055"),("0.05332","0.055")]:
        assert s.count(old)==1
        s=s.replace(old,new)
    path.write_text(s)
