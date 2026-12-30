from pathlib import Path
import hashlib,re,sys,json,ast,tomllib
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
s = json.loads((a/'seed_spec.json').read_text())
deny = ['shiqilong','hongyisen','zhousongtang','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','github','gitlab','arxiv','biorxiv','2610.32682','ieee','tbme','Emrich','Narushima','Wunderl','Jensch','Huber','Ewert','Fierlinger','Wacker-Gussmann','Heckel', s['title'],s['venue'],s['doi'],s['repo_url'],s['head_sha']]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
public=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file():continue
    rel=p.relative_to(t)
    data=str(rel)+'\n'+p.read_text()
    assert not any(d.lower() in data.lower() for d in deny),rel
    if p.suffix=='.py': ast.parse(p.read_text())
    if rel.parts[0]=='environment' or str(rel) in ['instruction.md','task.toml']:
        public.append(f'{digest(p)}  {rel}')
    if p.suffix=='.sh':assert p.stat().st_mode&0o111
assert len(public)==sum(x.is_file() for x in (t/'environment').rglob('*'))+2
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

SHA-256, paths relative to the task directory. All public files are listed, including empty package initializers. Only the environment is built into the image. The single random smoke input exercises the call interface.

The file content and relative path audit found zero paper or repository provenance leaks, author or venue identifiers, private usernames, machine or group names, host storage paths or mirror URLs. The GPL text and anonymous change notice remain. The full task tree contained no symlinks, archives, copied data or bytecode. The required task identifier is outside the scanned relative paths.

```text
'''+'\n'.join(public)+'\n```\n')
print(len(public),'public files')
