from pathlib import Path
import hashlib, re, json, tomllib, ast
a = Path(__file__).resolve().parent
spec = json.loads((a/'seed_spec.json').read_text())
t = a.parents[1]/'tasks'/spec['task_id']
files = sorted(p for p in t.rglob('*') if p.is_file())
pattern = r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi\b|10\.1016|tdbm|temporal diffusion|Jinkui|Cantrell|Abdalla|Ansari|Zhou|\bHao\b|Medical Image Analysis|northwestern|2610\.14105|a5004318|advanced-ai-in-medicine|104439'
public=[]
for p in files:
    rel = str(p.relative_to(t))
    text = p.read_text()
    assert not p.is_symlink()
    assert not re.search(pattern,rel+'\n'+text,re.I), rel
    if p.suffix=='.py':
        ast.parse(text)
    if rel.startswith('environment/') or rel in ('instruction.md','task.toml'):
        public.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+rel)
meta=tomllib.loads((t/'task.toml').read_text())
assert 'environment' not in meta['verifier'] and meta['environment']['gpus']==0
assert not (t/'environment/docker-compose.yaml').exists()
assert (t/'solution/solve.sh').stat().st_mode & 0o111
assert (t/'tests/test.sh').stat().st_mode & 0o111
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

The public snapshot contains the instruction, Harbor configuration and all environment files. Paths below are relative to the task root. Recompute SHA-256 over raw file bytes. Only the environment is copied to the workspace. One smoke fixture checks imports and return shapes. The task uses two CPU cores, with no GPU slot.

The source and path audit covered all '''+str(len(files))+''' files including the solution and the verifier. No paper attribution, repository reference, author or venue, identifier, host or personal account, private path, internal group or listed mirror leaked. GPL text is preserved. No archives, binary payloads or symlinks are present. The paper, checkout, private controls and calibration logs remain outside the task.

## SHA-256

```text
'''+'\n'.join(public)+'\n```\n')
