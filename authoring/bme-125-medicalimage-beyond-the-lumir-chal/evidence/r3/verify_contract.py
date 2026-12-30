from pathlib import Path
import hashlib, tomllib, ast
base = Path(__file__).resolve().parent
a = base.parents[1]
task = a.parents[1]/'tasks'/a.name
for line in (a/'b-controls/independent/frozen.sha256').read_text().splitlines():
    sha, filename = line.split()
    src = task/'tests'/Path(filename).name
    if src.name=='metrics.py':
        backup=base/'frozen-metrics.py'
        assert backup.read_text().split('def pull(')[1]==src.read_text().split('def pull(')[1]
        assert backup.read_text().split('limits =')[0]==src.read_text().split('limits =')[0]
        src = backup
    assert hashlib.sha256(src.read_bytes()).hexdigest()==sha
up=(a/'upstream-repo/TransMorph/models/TransMorph.py').read_text()
code=(task/'environment/registration.py').read_text()
def methods(src):
    obj=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='VecInt')
    return [ast.dump(n) for n in obj.body if getattr(n,'name',None) in ('__init__','forward')]
assert len(methods(code))==2 and methods(code)==methods(up)
conf=tomllib.loads((task/'task.toml').read_text())
assert conf['verifier']=={'timeout_sec':600.0} and conf['environment']['gpus']==0
assert not (task/'environment/docker-compose.yaml').exists()
assert (task/'solution/solve.sh').stat().st_mode & 0o111
assert (task/'environment/Dockerfile').read_text().startswith('FROM bmebench-base-imaging-gpu:arm64\n')
assert set(p.relative_to(task).as_posix() for p in task.rglob('*') if p.is_file()) == {str(Path(line.split()[1]).relative_to('tasks/'+a.name)) for line in (base/'current.sha256').read_text().splitlines()}
print('Passed frozen verifier, upstream VecInt, Harbor, executable and file-set checks')
