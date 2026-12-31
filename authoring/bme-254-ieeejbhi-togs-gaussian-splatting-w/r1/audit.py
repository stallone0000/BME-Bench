"""Check release contents, statistics and public/private consistency."""
from pathlib import Path
import ast, json, re, subprocess, tomllib, hashlib
a=Path(__file__).resolve().parents[1]
root=a.parents[1]/'tasks'/a.name
subprocess.run(['python3',str(a/'audit.py')],check=True)
handoff=(a/'PUBLIC-HANDOFF.md').read_text()
for sha,rel in re.findall(r'^([a-f0-9]{64})  (.*)$',handoff,re.M):
    assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==sha
assert len(re.findall(r'^([a-f0-9]{64})  (.*)$',handoff,re.M))==12
contract=(root/'environment/CONTRACT.md').read_text()
for p in [root/'solution/solve.sh',root/'tests/test.sh',a/'box.sh',*a.glob('a-controls/*/run.sh')]:
    subprocess.run(['bash','-n',str(p)],check=True)
for p in [root/'solution/solve.sh',*root.glob('environment/**/*.py')]:
    assert not re.search(r'/tests|/logs|phantom_gen|/opt/reference|regime_idx|9135207',p.read_text())
assert all(not p.is_symlink() for p in root.rglob('*'))
v=ast.parse((root/'tests/verifier.py').read_text())
config={n.targets[0].id:ast.literal_eval(n.value) for n in v.body if isinstance(n,ast.Assign)}
assert config['MAX_RUNTIME_SEC']==585 and config['MAX_RSS_MB']==3072
assert config['STUDIES_PER_REGIME']==36 and '36 independent studies' in contract
assert tomllib.loads((root/'task.toml').read_text())['verifier']['timeout_sec']==600
for label,cap in zip(['Pooled','F=20','F=19','F=18','F=17'],[config['POOLED_LIMITS']]+config['CAPS']):
    assert '|'+label+'|'+'|'.join(map(str,cap.values()))+'|' in contract
assert all(lim<sum(row[k] for row in config['CAPS'])/4 for k,lim in config['POOLED_LIMITS'].items())
for entry in ['environment/smoke.py','environment/driver.py','environment/scene/gaussian_model.py','environment/gaussian_renderer/__init__.py','environment/utils/general_utils.py','tests/render_core.cpp']:
    assert (root/entry).read_bytes()==(a.parents[1]/'easy-pool'/(a.name+'__round-0')/entry).read_bytes()
print('Verified manifest, public API, smoke, renderer, budgets, scripts, 30 limits and 6 nonredundant pooled constraints')
