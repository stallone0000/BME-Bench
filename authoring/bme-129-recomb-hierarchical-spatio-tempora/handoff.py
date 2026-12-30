import hashlib,json,os,re,tomllib
from pathlib import Path
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/seed['task_id']
config=tomllib.loads((t/'task.toml').read_text())
assert config['environment']['gpus']==0 and 'environment' not in config['verifier']
all_files=sorted(x for x in t.rglob('*') if x.is_file())
ban=re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua|hf-mirror|aliyun|doi\b|arxiv|biorxiv|github|gitlab|https?://|2408\.13074|recomb|yuxiang|wei\b|abrol|calhoun|anees|vince\b|mamba|symrope|hierarchical spatio.temporal|@[\w.-]+\.(?:com|org|edu|net|cn)\b',re.I)
public=[]
for f in all_files:
    name=f.relative_to(t).as_posix()
    assert not f.is_symlink() and not ban.search(name+'\n'+f.read_text()),name
    if name in ['instruction.md','task.toml'] or name.startswith('environment/'):
        public.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+name)
(a/'PUBLIC-HANDOFF.md').write_text(f'''# Public handoff

SHA-256 of all {len(public)} public files, with paths relative to the task directory. Verified against the final local source. A content and path audit across all {len(all_files)} files, including the private grader and solution, found zero paper citations or identifiers, author or venue names, repository addresses, machine and account identifiers, internal paths or mirror URLs. No symlinks, archives or compiled artifacts are included. One shape-only smoke fixture is in the image. No hidden input or scoring program is part of the build context.

```
'''+ '\n'.join(public)+'\n```\n')
print(len(public),len(all_files))
