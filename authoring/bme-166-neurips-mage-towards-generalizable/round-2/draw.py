import secrets, shutil, subprocess
from pathlib import Path
v = Path(__file__).resolve().parent
task = v.parents[2]/'tasks'/v.parent.name
subprocess.run(['sha256sum','-c',str(v/'locked.sha256')],cwd=task,check=True)
p = v/'heldout'
shutil.copytree(task/'tests', p)
seeds = [secrets.randbits(48) for _ in range(5)]
assert len(set(seeds)) == 5
r = p/'run_verifier.py'
data = r.read_text()
for old,new in zip([73195001,73195011,73195029,73195047,73195073],seeds):
    assert data.count(str(old))==1
    data=data.replace(str(old),str(new))
r.write_text(data)
(v/'seeds.txt').write_text(''.join(str(x)+'\n' for x in seeds))
