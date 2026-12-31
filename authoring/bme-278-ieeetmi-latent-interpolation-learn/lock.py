import hashlib,ast,json
from pathlib import Path
root = Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
tests = root/'tests'
exec('def locked'+(tests/'verify.py').read_text().split('def locked')[1].split('def engine')[0])
(tests/'locked.json').write_text(json.dumps({p.name:hashlib.sha256(locked(p.name,p.read_bytes())).hexdigest() for p in sorted((root/'environment').iterdir()) if p.suffix in {'.py','.bin'} and p.name!='smoke.py'},indent=2)+'\n')
