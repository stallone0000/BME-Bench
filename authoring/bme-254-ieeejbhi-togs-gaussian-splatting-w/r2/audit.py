from pathlib import Path
import ast,hashlib,re,subprocess,json,tomllib
d=Path(__file__).resolve().parent
a=d.parent
root=a.parents[1]
t=root/'tasks'/a.name
old=root/'easy-pool'/(a.name+'__round-1')
subprocess.run(['python3',str(a/'audit.py')],check=True)
subprocess.run(['python3',str(d/'recover.py')],check=True)
for f in [t/'solution/solve.sh',t/'tests/test.sh',a/'box.sh',d/'check.sh',*a.glob('a-controls/*/run.sh')]:
    subprocess.run(['bash','-n',str(f)],check=True)
for p in [t/'solution/solve.sh',*t.glob('environment/**/*.py')]:
    assert not re.search(r'/tests|/logs|study_synth|/opt/reference|regime_idx|4268401',p.read_text())
for p in [*t.glob('environment/**/*.py'),t/'tests/render_engine.cpp',t/'task.toml',t/'environment/LICENSE.md']:
    assert (old/p.relative_to(t)).read_bytes()==p.read_bytes()
for folder,manifest in [(t,d/'frozen.sha256'),(t,a/'PUBLIC-HANDOFF.md'),(a/'a-controls/r1_winner',a/'a-controls/r1_winner/SHA256SUMS')]:
    entries=re.findall(r'^([a-f0-9]{64})  (.*)$',manifest.read_text(),re.M)
    assert len(entries)=={'frozen.sha256':18,'PUBLIC-HANDOFF.md':12,'SHA256SUMS':5}[manifest.name]
    for sig,rel in entries: assert hashlib.sha256((folder/rel).read_bytes()).hexdigest()==sig
contract=(t/'environment/CONTRACT.md').read_text()
config={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse((t/'tests/run_verifier.py').read_text()).body if isinstance(n,ast.Assign)}
assert config['WALL_LIMIT_SEC']==585 and config['RSS_LIMIT_MIB']==3072
assert f"{config['STUDIES_PER_REGIME']} independent studies" in contract
assert tomllib.loads((t/'task.toml').read_text())['verifier']['timeout_sec']==600
caps=list(config['CEILINGS'].values())
for label,cap in zip(['Pooled','F=20','F=19','F=18','F=17'],caps):
    assert '|'+label+'|'+'|'.join(map(str,cap.values()))+'|' in contract
assert all(lim<sum(row[k] for row in caps[1:])/4 for k,lim in caps[0].items())
assert not any(p.is_symlink() for p in t.rglob('*'))
print('Frozen tree, public hashes, winner replay, API, blank smoke, independent raster, budgets and all 30 limits verified. Six pooled limits are strictly tighter than the corresponding average local limit.')
