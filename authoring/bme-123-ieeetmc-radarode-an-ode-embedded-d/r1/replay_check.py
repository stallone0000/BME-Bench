from pathlib import Path
import json,sys,hashlib
base=Path(__file__).resolve().parent
w=base.parent/'a-controls/r0_winner'
old=json.loads(Path(sys.argv[1]).read_text())
new=json.loads((base/'replay/results.json').read_text())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
print('Reference trial receipt',digest(Path(sys.argv[1])))
print('Replayed receipt',digest(base/'replay/results.json'))
print('Peak RSS in KiB',old.pop('peak_kib'),new.pop('peak_kib'))
assert old==new and old['counts']['pass']==174
print('All 174 checks, raw metrics, bounds, limits and group outcomes exactly equal')
for line in (w/'files.sha256').read_text().splitlines():
    h,name=line.split()
    assert digest(w/name)==h
    print(h,name)
