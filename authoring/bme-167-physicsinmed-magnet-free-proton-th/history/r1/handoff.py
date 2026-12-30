import hashlib, re, json, tomllib
from pathlib import Path
base = Path(__file__).resolve().parent
seed = json.loads((base/'seed_spec.json').read_text())
task = base.parents[1]/'tasks'/seed['task_id']
public = sorted([p for p in (task/'environment').rglob('*') if p.is_file()]+[task/'task.toml',task/'instruction.md'])
common = r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun'
specific = r'github|gitlab|arxiv|biorxiv|\bdoi\b|10\.1088|2606\.03562|aeb103|nair|cattin|mühlenen|muhlenen|bieder|zhang|physics in medicine|magnet-free|iop publishing|journal|conference'
for p in task.rglob('*'):
    assert not p.is_symlink()
    if not p.is_file(): continue
    src=p.read_text()
    assert not re.search(common,src,re.I),p
    if p.name!='LICENSE':
        assert not re.search(specific,src,re.I),p
        for term in ['title','venue','doi','repo_url','head_sha']:
            assert seed[term].lower() not in src.lower()
assert (task/'tests/LICENSE').read_bytes()==(base/'upstream-repo/LICENSE').read_bytes()
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
lines = ['# Public handoff for Round 1','','The three engine methods retain their signatures. The fixed driver now executes only the reservations on each respiratory feedback path. CONTRACT.md defines the pass incidence, pulse increments, residual heat, dose endpoints, resource envelopes and binary limits. The workspace smoke check uses one reservation and no performance test.','','The participant surface comprises the following files. SHA-256 digests are relative to the task root.','','```']
for p in public:
    lines.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task)))
lines += ['```','','All public files are plain text. No publication identifiers, author names, venue, repository URL, private path, user, host, group or mirror reference was found. The Docker build context contains the CPU workspace and one interface-only smoke case. No solution or hidden data is copied into the image. The complete task was scanned for forbidden infrastructure strings. The full original copyright and permission notice is retained with the non-public verifier.']
(base/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines)+'\n')
print(len(public), 'files audited')
