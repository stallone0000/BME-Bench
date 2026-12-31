from pathlib import Path
import shutil
a=Path(__file__).resolve().parent
r=a/'receipts'
seed=int((r/'fresh.seed').read_text())
tests=a.parents[1]/'tasks'/a.name/'tests'
dest=r/'fresh-tests'
shutil.copytree(tests,dest,dirs_exist_ok=True)
p=dest/'run_verifier.py'
s=p.read_text()
assert s.count('seed=2026123047')==1
p.write_text(s.replace('seed=2026123047','seed='+str(seed)))
