from pathlib import Path
import hashlib, re, json, tomllib
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
spec=json.loads((a/'seed_spec.json').read_text())
deny=['Boundary Constraint','Constraint-Free Biomechanical','Zixin','Yang','Simon','Merrell','Linte','IEEE','TMI','arXiv','biorxiv','doi:', 'doi.org','github','gitlab','2403.09964','3515632','BCF-FEM','zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun',spec['head_sha'],spec['repo_url'],spec['title']]
public=[]
for p in sorted(task.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir(): continue
    rel=p.relative_to(task)
    data=str(rel)+'\n'+p.read_text()
    for word in deny:
        assert word.lower() not in data.lower(), (word,p)
    assert not re.search(r'https?://|10\.\d{4,}/|\b\d{4}\.\d{5}\b',data)
    if rel.parts[0] in ['environment','instruction.md','task.toml']:
        public.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}')
meta=tomllib.loads((task/'task.toml').read_text())
assert meta['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192) and meta['verifier']==dict(timeout_sec=600.)
print('Public files',len(public))
(a/'PUBLIC-HANDOFF.md').write_text('''# Public file manifest

SHA-256 digests are relative to the task root. They include all environment sources, the single interface smoke check, instructions and task configuration. The solution, verifier and private records are outside the public build context.

The entire task tree was checked as UTF-8 text, including filenames. No provenance or anonymity leaks were found. Checks covered paper identifiers and title, author and venue names, source links and commit, personal identifiers, host and group names, shared paths and mirror names. There are no archives, symlinks or embedded binaries. The engine identifiers refer to the supplied source interfaces. The image uses the authorized CPU base without a compose override.

```text
'''+'\n'.join(public)+'\n```\n')
