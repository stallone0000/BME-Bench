from pathlib import Path
import json,ast,hashlib,tomllib,subprocess,sys
a=Path(__file__).resolve().parents[1]
r=a/'repair'
t=a.parents[1]/'tasks'/a.name
subprocess.run([sys.executable,str(a/'audit.py')],check=True)
env=t/'environment'
assert (r/'locked-contract.md').read_bytes()==(env/'CONTRACT.md').read_bytes()
for f in (t/'tests').iterdir():
    assert f.read_bytes()==(r/'release'/f.name).read_bytes()
    if f.name!='sim_gait.py':
        assert f.read_bytes()==(r/'independent'/f.name).read_bytes()
    else:
        line='seed_base: int = '
        assert f.read_text().replace(line+'283000',line+(r/'fresh.seed').read_text().strip())==(r/'independent'/f.name).read_text()
    if f.name=='sim_gait.py':
        assert f.read_bytes()==(r/'original'/f.name).read_bytes()
q=ast.parse((t/'tests/verify_bme283.py').read_text())
limits=[list(ast.literal_eval(node.value).values()) for node in q.body if isinstance(node,ast.Assign) and node.targets[0].id.endswith('_LIMITS')]
table=[list(map(float,row.split('|')[-3:-1])) for row in (env/'CONTRACT.md').read_text().splitlines() if row.startswith('| ') and 'Trial value' not in row]
assert limits==list(map(list,zip(*table)))
for n,source in [('frames','scripts/external_validation/06_export_virtual_imu.py'),('gait','scripts/external_validation/15_infer_gait_cycles.py')]:
    def functions(path):
        return {node.name:ast.dump(node) for node in ast.parse(path.read_text()).body if isinstance(node,ast.FunctionDef)}
    orig=functions(a/'upstream-repo'/source)
    copy=functions(env/(n+'.py'))
    shared=[key for key in copy if key in orig]
    assert all(copy[key]==orig[key] for key in shared)
    assert len(shared)>=(3 if n=='frames' else 6)
    print(n,'upstream AST matches',shared)
for i,impl in [(3,'decoupled_or_static'),(4,'strong_competent_baseline')]:
    blocks=next((a/'b-controls').glob('ctrl'+str(i)+'*.sh')).read_text().split("'''")
    assert (a/'a-controls'/(impl+'.py')).read_text()==blocks[1]+'\n'+blocks[3]
print('Verified original simulator, staged files, thresholds, controls and anonymity')
