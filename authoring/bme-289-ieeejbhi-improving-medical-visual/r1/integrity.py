from pathlib import Path
import ast, re, hashlib, subprocess
t = Path('../../../tasks/bme-289-ieeejbhi-improving-medical-visual')
repo=Path('../upstream-repo').resolve()
sha=subprocess.check_output(['git','-c','safe.directory='+str(repo),'-C',repo,'rev-parse','HEAD'],text=True).strip()
assert sha=='11c165128f81e630eeab834a2d856f283eb9d374'
print('pinned',sha)
def node(path,name):
    return next(x for x in ast.parse(path.read_text()).body if getattr(x,'name','')==name)
for name in ['clones','MultiHeadedAttention']:
    assert ast.dump(node(repo/'place/models/triplet_align/img_disease_encoder.py',name))==ast.dump(node(t/'environment/encoder.py',name))
    print(name,'upstream AST matches')
for file in ['encoder.py','alignment.py','smoke.py','Dockerfile']:
    assert (t/'environment'/file).read_bytes()==(Path('../../../easy-pool')/(t.name+'__round-0')/'environment'/file).read_bytes()
    print(file,'unchanged from archived task')
c=(t/'environment/CONTRACT.md').read_text()
v=(t/'tests/run_verifier.py').read_text()
limits=ast.literal_eval(next(i for i in ast.parse(v).body if isinstance(i,ast.Assign) and i.targets[0].id=='METRIC_BOUNDS').value)
assert len(limits)==6
for key,(p,r) in limits.items():
    assert f'| {key} | {p:.3f} | {r:.3f} |' in c
    print(key,p,r)
for line in Path('frozen.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((t/name).read_bytes()).hexdigest()==digest
print('freeze matches')
