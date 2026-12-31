"""Check anonymous text, pinned source overlap and the frozen integration path."""
from pathlib import Path
import hashlib,subprocess,json,re
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
repo=(a/'upstream-repo').resolve()
source=repo/'aimmd'
seed=json.loads((a/'seed_spec.json').read_text())
assert subprocess.check_output(['git','-c',f'safe.directory={repo}','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==seed['head_sha']
manifest=json.loads((a/'r1/tests/manifest.json').read_text())
assert manifest==json.loads((task/'tests/manifest.json').read_text())
for name,sha in manifest['full_files'].items():
    assert hashlib.sha256((task/'environment'/name).read_bytes()).hexdigest()==sha
for name,entry in manifest['prefix_files'].items():
    raw=(task/'environment'/name).read_bytes()
    assert hashlib.sha256(raw[:entry['prefix_len']]).hexdigest()==entry['prefix_sha256']
for name,section in [('rcmodel','base'),('trainset','base'),('selector','ops')]:
    upstream=set((source/section/(name+'.py')).read_text().splitlines())
    lines=(task/'environment/core'/(name+'.py')).read_text().split('# === EXTENSION ===')[0].splitlines()
    code=[line for line in lines if line.strip() and not line.lstrip().startswith('#')]
    overlap=sum(line in upstream for line in code)
    print(name,overlap,len(code))
    assert overlap>.8*len(code)
subprocess.run(['python3',str(a/'handoff.py')],check=True)
urls=set()
files=sorted(p for p in task.rglob('*') if p.is_file())
for p in files:
    urls.update(re.findall(r'https?://[^\s>)]*',p.read_text()))
assert all(re.match(r'https?://(fsf.org|www.gnu.org)/',url) for url in urls)
assert not (task/'README.md').exists()
print('Scanned',len(files),'files. URLs',sorted(urls))
(a/'receipts/files.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task))+'\n' for p in files))
