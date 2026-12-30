import hashlib,json,sys
from pathlib import Path
t=Path(sys.argv[1])
h={}
for name,marker in [('pipeline',''),('import_matrix',''),('coverage_qc','def calibrate('),('recovery','def recover(')]:
    data=(t/'environment'/(name+'.py')).read_bytes()
    h[name+'.py']=[marker,hashlib.sha256(data.split(marker.encode())[0] if marker else data).hexdigest()]
(t/'tests/checks.json').write_text(json.dumps(h,indent=2)+'\n')
