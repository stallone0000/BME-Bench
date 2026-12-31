from pathlib import Path
import hashlib,json
task=Path('tasks')/Path(__file__).resolve().parent.name
out={}
for f in sorted((task/'environment').rglob('*')):
    if f.suffix not in ('.py','.json') or f.name=='smoke.py': continue
    data=f.read_bytes()
    out[str(f.relative_to(task/'environment'))]=[len(data.split(b'        raise NotImplementedError\n')[0]) if f.parent.name=='data' else 0,hashlib.sha256(data.split(b'        raise NotImplementedError\n')[0] if f.parent.name=='data' else data).hexdigest()]
(task/'tests/hashes.json').write_text(json.dumps(out,indent=2)+'\n')
