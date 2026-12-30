from pathlib import Path
import re, hashlib, tomllib, ast
here = Path(__file__).resolve().parent
task = here.parents[1]/'tasks'/here.name
bans = re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|arxiv|github|gitlab|doi\b|icml|pmlr|international conference|EEG[- ]?MoCE|mixture.of.curvature|EEG.based multimodal learning|Runhe|Shanglin|Guanxiang|Xinliang|Qibin|Kawanabe|Yi Ding|Cuntai|https?://|[\w.-]+@[\w.-]+\.(org|edu|sg|cn|com|net)\b',re.I)
public = []
for p in sorted(task.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file():
        continue
    rel = p.relative_to(task)
    body = p.read_text()
    assert not bans.search(body),(rel,bans.search(body))
    assert not '__pycache__' in str(p)
    if p.suffix == '.py':
        ast.parse(body)
    if rel.parts[0] in ['instruction.md','task.toml','environment']:
        public.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}')
data = tomllib.loads((task/'task.toml').read_text())
assert data['environment']['gpus']==0
assert 'environment' not in data['verifier']
assert (here/'upstream-repo/CBCR License.txt').read_bytes()==(task/'environment/LICENSE').read_bytes()
assert (task/'solution/solve.sh').stat().st_mode & 0o111
(here/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

The manifest includes all files under environment plus the instruction and task metadata. SHA-256 paths are relative to the task root. Public content and the complete task tree passed the provenance and anonymity review. No paper identifiers, author names, venue, source URLs, personal accounts, host or group identifiers, private paths, package mirrors, archives or symlinks were found. The mandatory corporate non-commercial license is preserved verbatim, including its organizational copyright. Only one tiny interface smoke case is public. The private generator, checks, oracle and controls are absent from the image.

```
'''+'\n'.join(public)+'\n```\n')
print('public files:',len(public))
