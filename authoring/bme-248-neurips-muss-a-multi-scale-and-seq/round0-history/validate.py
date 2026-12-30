from pathlib import Path
from hashlib import sha256
import ast, re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
for file in t.rglob('*.py'):
    ast.parse(file.read_bytes())
for src in ['paper.pdf','paper.txt','upstream-repo']:
    assert (a/src).is_symlink() and (a/src).exists()
for f in ['tests/test.sh','solution/solve.sh']:
    assert (t/f).stat().st_mode & 0o111
md=(t/'environment/CONTRACT.md').read_text()
grader=(t/'tests/grade.py').read_text()
limits=re.findall(r'^(?:LIMIT|WORST) = np.array\((\[.*\])\)',grader,re.M)
pairs=re.findall(r'^\| [^|]+ \| ([0-9.]+) \| ([0-9.]+) \|$',md,re.M)
assert [list(map(float,row)) for row in zip(*pairs)]==[ast.literal_eval(s) for s in limits]
hashes=re.findall(r'^([0-9a-f]{64})  (.*)$',(a/'PUBLIC-HANDOFF.md').read_text(),re.M)
assert len(hashes)==8
for digest,path in hashes:
    assert sha256((t/path).read_bytes()).hexdigest()==digest
print("Public file hashes, metric bounds, file modes, Python syntax and symlink targets OK")
