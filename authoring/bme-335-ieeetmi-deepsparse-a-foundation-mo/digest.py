import json
from pathlib import Path
import hashlib
task=Path('../../tasks')/json.load(open('seed_spec.json'))['task_id']
files={}
for p in sorted((task/'environment').glob('*.py')):
 if p.name=='smoke.py':continue
 b=p.read_bytes().split(b'    # Extension')[0].rstrip()
 files[p.name]=(len(b),hashlib.sha256(b).hexdigest(),b'# Extension' in p.read_bytes())
(task/'tests'/'manifest.json').write_text(json.dumps(files,indent=2)+'\n')
