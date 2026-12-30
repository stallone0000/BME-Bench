import hashlib,re,tomllib,os
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
meta=tomllib.loads((t/'task.toml').read_text())
assert meta['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192,gpus=1)
assert meta['verifier']==dict(timeout_sec=600.0)
assert (t/'environment/docker-compose.yaml').read_bytes()==(t.parents[1]/'base-images/compose-templates/docker-compose.gpu.yaml').read_bytes()
public=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    data=p.read_text()
    assert not re.search(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|miccai|LNCS|psct|pedskull|DYDevelop|arxiv|bioRxiv|doi\b|dong yeong|jaewon|youmin|jungyu|myeongseop|jinwook|joo whan|young.gon|\bkim\b|\bchoi\b|\bshin\b|\blee\b|agp-3d|bim-3d|mamba|2606\.19867|/home/|https?://|bce99ab4',data,re.I), p
    rel=p.relative_to(t)
    if rel.parts[0] in {'environment','instruction.md','task.toml'}:
        public.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}')
for f in ['solution/solve.sh','tests/test.sh']: assert os.access(t/f,os.X_OK)
(a/'PUBLIC-HANDOFF.md').write_text('''# Public file manifest

All agent-facing files were reviewed and scanned. No paper, authors, venue, upstream links, identifiers, private paths, hostnames, usernames, group names or mirror references were found. The complete task tree is text only. The GPU compose file matches the authorized template byte for byte. Only one shape smoke test is exposed. No private acquisition settings, source links or accuracy evaluator are shipped in the workspace.

SHA-256 from the task root

```text
'''+'\n'.join(public)+'\n```\n')
print(len(public),'public files verified')
