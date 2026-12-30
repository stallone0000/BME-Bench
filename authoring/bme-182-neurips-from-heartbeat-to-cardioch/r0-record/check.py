"""Cross-check frozen package, proof of operator identity and numerical evidence."""
import subprocess
import sys
import re
from pathlib import Path
import ast
import hashlib
import tomllib

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
en=t/'environment'
subprocess.run([sys.executable,'prove.py'],cwd=a,check=True)
for p in t.rglob('*.py'):
    compile(p.read_text(),str(p),'exec')
for p in t.rglob('*.sh'):
    subprocess.run(['bash','-n',p],check=True)
    assert p.stat().st_mode&0o111
text=(en/'CONTRACT.md').read_text()
header, *rows=text.split('Pooled limit | Each regime |')[1].strip().splitlines()
nums=[[float(e) for e in row.split('|')[2:4]] for row in rows[:6]]
g=(t/'tests/grade.py').read_text()
for i, key in enumerate(('LIMITS','CAPS')):
    assert [z[i] for z in nums]==ast.literal_eval(g.split(key+' = np.array(')[1].split(')')[0])
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
assert not (en/'docker-compose.yaml').exists()
manifest=(a/'PUBLIC-HANDOFF.md').read_text()
files={p.relative_to(t).as_posix() for p in [t/'task.toml',t/'instruction.md',*en.rglob('*')] if p.is_file()}
for hx, name in re.findall(r'^([a-f0-9]{64})  (.+)$',manifest,flags=re.M):
    assert hashlib.sha256((t/name).read_bytes()).hexdigest()==hx
    files.remove(name)
assert not files
print('All public hashes, code syntax, CPU metadata and 12 contract thresholds verified.')
