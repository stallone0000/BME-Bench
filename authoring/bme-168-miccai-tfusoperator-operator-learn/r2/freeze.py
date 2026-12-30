from pathlib import Path
import hashlib,sys,secrets,json
t=Path('../../../tasks')/Path.cwd().parent.name
out={str(p.relative_to(t)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(t.rglob('*')) if p.is_file()}
name=sys.argv[1]
with open(name+'-manifest.json','x') as f:
    json.dump(out,f,indent=2)
with open(name+'.seed','x') as f:
    print(secrets.randbits(48),file=f)
