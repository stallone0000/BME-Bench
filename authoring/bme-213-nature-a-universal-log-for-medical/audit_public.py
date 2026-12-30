from pathlib import Path
import hashlib, re, tomllib, json, subprocess, ast
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
spec=json.loads((root/'seed_spec.json').read_text())
public=[task/'instruction.md',task/'task.toml',*sorted((task/'environment').rglob('*'))]
public=[p for p in public if p.is_file()]
for path in task.rglob('*'):
    assert not path.is_symlink()
    if not path.is_file():continue
    s=path.read_text()
    assert not re.search(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|medlog|mims-harvard|\bnature\b|global log|universal log|10\.1038|2510\.04033|vietnam|noori',s,re.I),path
    if path.suffix=='.py': ast.parse(s)
    if path.suffix=='.sh':
        assert path.stat().st_mode & 0o111
        subprocess.run(['bash','-n',str(path)],check=True)
    if path in public:
        authors=(root/'paper.txt').read_text().split('MedLog website:')[0].splitlines()[3:]
        for surname in re.findall(r'([A-Za-zÀ-ž]{4,})\d+', ' '.join(authors)):
            assert not re.search(r'\b'+surname+r'\b',s,re.I),(surname,path)
assert (task/'NOTICE').read_bytes()==(root/'upstream-repo'/'LICENSE').read_bytes()
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for k in ['audit.py','replay.py']:
    assert sha(task/'environment'/k) in (task/'tests/verify.py').read_text()
verifier = (task/'tests/verify.py').read_text()
contract = (task/'environment/CONTRACT.md').read_text()
for key, col in [('POOLED_LIMITS', -3), ('REGIME_LIMITS', -2)]:
    limits = ast.literal_eval(re.search(key+r' = (\{[^}]*\})', verifier)[1])
    assert len(limits) == 5
    for metric, limit in limits.items():
        row = next(l for l in contract.splitlines() if l.startswith('|'+metric.title()+'|'))
        assert float(row.split('|')[col]) == limit
text="""# Public handoff

SHA-256 over literal bytes, relative to task root. The seven build-context files, task metadata and instructions are the complete public surface. The only example is smoke.py. Manual review and automated scans found no paper attribution, author names, venue, identifiers, source links, local user or host names, internal paths, groups or mirror hosts on that surface. No packaged archives, generated caches, patient exports, credentials, hidden checks, seeds or solutions are in the build context. The original organizational copyright and permission notice remains in the package-level NOTICE outside the workspace. No compose file or GPU is needed.

```text
"""
text+=''.join(f'{sha(p)}  {p.relative_to(task)}\n' for p in public)+'```\n'
(root/'PUBLIC-HANDOFF.md').write_text(text)
print(text)
