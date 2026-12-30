from pathlib import Path
from hashlib import sha256
import ast, re, tomllib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
for file in t.rglob('*.py'):
    ast.parse(file.read_bytes())
for src in ['paper.pdf','paper.txt','upstream-repo']:
    assert (a/src).is_symlink() and (a/src).exists()
for f in ['tests/test.sh','solution/solve.sh']:
    assert (t/f).stat().st_mode & 0o111
md=(t/'environment/CONTRACT.md').read_text()
grader=(t/'tests/grader.py').read_text()
def const(key):
    return ast.literal_eval(next(n for n in ast.parse(grader).body if isinstance(n,ast.Assign) and n.targets[0].id==key).value)
limits=const('THRESHOLDS')
pairs=re.findall(r'^\| [^|]+ \| ([0-9.]+) \| ([0-9.]+) \|$',md,re.M)
assert [list(map(float,row)) for row in pairs]==[list(v.values()) for v in limits.values()]
assert len(pairs)==6
for mod in ['layers','assay','encoder']:
    data=(t/'environment'/f'{mod}.py').read_bytes()
    if mod=='encoder':
        data=data[:data.index(b'    def reconstruct(')]
        assert len(data)==const('EXPECTED_ENCODER_PREFIX_LEN')
        mod+='_prefix'
    assert sha256(data).hexdigest()==const('EXPECTED_'+mod.upper()+'_SHA256')
hashes=re.findall(r'^([0-9a-f]{64})  (.*)$',(a/'PUBLIC-HANDOFF.md').read_text(),re.M)
assert len(hashes)==8
for digest,path in hashes:
    assert sha256((t/path).read_bytes()).hexdigest()==digest
cfg=tomllib.loads((t/'task.toml').read_text())
assert cfg['environment']['cpus']==2 and cfg['verifier']['timeout_sec']==600
assert const('N_BATCHES_PER_REGIME')==8 and 'MEM_LIMIT_KIB = 3 * 1024 * 1024' in grader
print("All eight hashes, frozen sources, 12 limits, file modes, syntax, budgets and symlinks OK")
