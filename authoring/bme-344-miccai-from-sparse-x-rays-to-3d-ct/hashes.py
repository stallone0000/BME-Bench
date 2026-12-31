from pathlib import Path
import hashlib,json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
files={}
for f in sorted((t/'environment').glob('*')):
    if f.suffix not in ('.py','.f32') or f.name in ('smoke.py','ct2xrays.py'): continue
    b=f.read_bytes()
    if f.name=='image_noise_diffusion.py':
        m=b'# === Edit below this line ===\n'
        b=b[:b.index(m)+len(m)]
    files[f.name]=hashlib.sha256(b).hexdigest()
(t/'tests/hashes.json').write_text(json.dumps(files,indent=2)+'\n')
