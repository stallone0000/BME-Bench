from pathlib import Path
import shutil,secrets,json,hashlib
here=Path(__file__).resolve().parent
task=here.parents[2]/'tasks'/here.parent.name
freeze=here/'logs/round2/freeze.sha256'
manifest=''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(task)}\n' for p in sorted(task.rglob('*')) if p.is_file())
if not freeze.exists(): freeze.write_text(manifest)
assert manifest==freeze.read_text()
out=here/'validation2'
shutil.copytree(task/'tests',out,dirs_exist_ok=True)
f=here/'seeds2.json'
if not f.exists():
    f.write_text(json.dumps({key:secrets.randbelow(900000000)+10000000 for key in ('71501+k','72004','890214+i')},indent=2))
for k,v in json.loads(f.read_text()).items():
    p=out/('run_verifier.py' if k.endswith('+i') else 'workload_gen.py')
    s=p.read_text()
    assert s.count(k)==1
    p.write_text(s.replace(k,str(v)+k[len(k.split('+')[0]):]))
