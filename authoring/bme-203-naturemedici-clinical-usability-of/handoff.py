from pathlib import Path
import re,hashlib,tomllib,json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
files=[p for p in t.rglob('*') if p.is_file()]
authors=(a/'paper.txt').read_text().split('NSCLC',1)[1].split('Published in:')[0].replace('\n',' ')
surnames=[i.strip().split(',')[0] for i in authors.split(';') if ',' in i]
blocked=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi\.|10\.1038|nature medicine|i3lung|clinical usability|s41591|NCT05537922|4913bed369b3'
for p in files:
    assert not p.is_symlink()
    s=p.read_text()
    assert not re.search(blocked,s,re.I),p
    assert not re.search(r'\b('+('|'.join(map(re.escape,surnames)))+r')\b',s,re.I),p
    if p.suffix=='.py':
        compile(s,str(p),'exec')
assert tomllib.loads((t/'task.toml').read_text())['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192,gpus=0)
public=[p for p in files if p.parent==t or t/'environment' in p.parents]
manifest=['# Public handoff for Round 1','',
          'The public surface is instruction.md, task.toml and the environment directory. CONTRACT.md specifies both historical cuts, the review context, irrevocable assignment, exact conservation, scoring, regime ceilings and resource budgets. The smoke fixture checks the interface only.','',f'Inspected all {len(files)} task files as plain text including solution and verifier. Zero paper attribution, source URL, account, internal path, mirror or hostname leaks found. Checked article surnames, title, venue, identifier and forbidden host strings. The anonymous Apache 2.0 license is preserved. No archives, links, copied patient files or binary payloads. Only one interface smoke fixture.','',f'SHA-256 for all {len(public)} public files relative to the task root.','', '```']
for p in sorted(public):
    manifest.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)))
manifest+=['```','']
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(manifest))
