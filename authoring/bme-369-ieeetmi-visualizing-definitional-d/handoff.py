from pathlib import Path
import hashlib,re,tomllib
a=Path(__file__).parent
t=a.parents[1]/'tasks'/a.name
public=sorted([t/'instruction.md',t/'task.toml',*(t/'environment').rglob('*')])
allfiles=sorted(t.rglob('*'))
doc=['# Public handoff','', 'The public files below passed a case-insensitive text and path audit for paper identifiers, names, venue, code-host links, local account and host identifiers, group names, shared paths and mirror URLs. No provenance or anonymity leaks in this public set. No archives or symlinks. The full submission retains the upstream MIT notice under private tests/LICENSE. Do not deliver tests or solution to the solving agent.','', 'SHA-256 relative to task root','', '```text']
for path in allfiles:
    assert not path.is_symlink()
    if not path.is_file():continue
    contents=str(path.relative_to(t))+'\n'+path.read_text()
    assert not re.search(r'zhousongtang|shiqilong|hongyisen|stallone|labdata|spark-7873|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|github|gitlab|10\.1109|arxiv|biorxiv|2501\.12178|3698240|2026\.369|ieee|medical imaging|definitional[_ ]divergence|manifold alignment',contents,re.I),path
    if path in public:
        assert not re.search(r'di\s*folco|bernardino|clarysse|duchateau|\btmi\b|fcd08793|\bdoi\b',contents,re.I)
        doc.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path.relative_to(t)))
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(doc+['```','']))
