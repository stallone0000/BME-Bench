from pathlib import Path
import re,hashlib,tomllib,subprocess
root = Path(__file__).resolve().parent
task = root.parents[1]/'tasks'/root.name
sensitive = re.compile(r'github|gitlab|cr[-_ ]solver|iros|arxiv|biorxiv|\bdoi\b|2607\.11340|ieee|heqing|linqing|linjiang|yang yi|si liu|noietch|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|1fca0a5a',re.I)
public=[]
for p in task.rglob('*'):
    rel=p.relative_to(task)
    assert not p.is_symlink() and not sensitive.search(str(rel))
    if not p.is_file(): continue
    code=p.read_text()
    assert not sensitive.search(code),p
    if p.suffix=='.py': compile(code,str(p),'exec')
    if p.suffix=='.sh':
        assert p.stat().st_mode & 0o111
        subprocess.run(['bash','-n',str(p)],check=True)
    if rel.parts[0]=='environment' or len(rel.parts)==1:
        public.append(str(rel))
toml=tomllib.loads((task/'task.toml').read_text())
assert toml['environment']['gpus']==0 and 'environment' not in toml['verifier']
assert not (task/'environment/docker-compose.yaml').exists()
assert (task/'environment/LICENSE').read_bytes()==(root/'upstream-repo/LICENSE').read_bytes()
digest=subprocess.check_output(['sha256sum',*sorted(public)],cwd=task,text=True)
(root/'PUBLIC-HANDOFF.md').write_text('''# Round 0 public manifest

All public files are listed below, relative to the task directory. SHA-256 covers file contents including the empty package initializer. The Docker context contains only the contract, the starter package, one interface fixture, the license and Dockerfile. CPU only.

The file names and UTF-8 contents throughout the task were scanned for paper identity, authors, venue, identifiers, source links, personal names, machine and group names, infrastructure paths and mirror URLs. No matches or provenance leaks were found. The Apache license with its original organizational notice is preserved. No archives, symlinks or binary files are present. The public tree contains no reference planner, case generator, test data, authoring notes or development artifacts.

```text
'''+digest+'''```
''')
print(digest)
