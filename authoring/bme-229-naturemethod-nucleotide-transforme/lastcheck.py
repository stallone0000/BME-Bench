from pathlib import Path
import hashlib
import re
import json
import subprocess
root=Path.cwd()
t=Path('../../tasks')/root.name
for line in Path('PUBLIC-HANDOFF.md').read_text().splitlines():
    if re.match('^[a-f0-9]{64}  ',line):
        digest,name=line.split('  ')
        assert digest==hashlib.sha256((t/name).read_bytes()).hexdigest()
for p in (t/'tests').iterdir():
    assert (Path('holdout')/p.name).read_text()==p.read_text().replace('SEED = 19887','SEED = 240635779')
for p in (t/'solution/solve.sh',t/'tests/test.sh',*Path('a-controls').glob('*.sh')):
    subprocess.run(['bash','-n',p],check=True)
    assert p.stat().st_mode&0o111
src=json.loads(Path('seed_spec.json').read_text())
for p,k in [('paper.txt','local_paper_txt'),('paper.pdf','local_paper_pdf'),('upstream-repo','local_repo_dir')]:
    assert Path(p).is_symlink() and Path(p).resolve()==Path(src[k]).resolve()
print('source links, public hashes, executable scripts and locked suite verified')
