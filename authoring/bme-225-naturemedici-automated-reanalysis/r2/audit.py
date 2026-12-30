from pathlib import Path
import json, ast, hashlib, re, subprocess, sys
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
subprocess.run([sys.executable,a/'audit.py'],check=True)
p=a/'PUBLIC-HANDOFF.md'
manifest=p.read_text().split('```text')[1]
for row in manifest.split('```')[0].strip().splitlines():
    sig,name=row.split()
    assert hashlib.sha256((t/name).read_bytes()).hexdigest()==sig
for file in t.rglob('*'):
    if file.is_file():
        assert not re.search(r'(?i)/home/|mirror\.com|modelscope|1b002ed54c|automated reanalysis of genomic data|\x00',file.read_text())
contract=(t/'environment/CONTRACT.md').read_text()
ceilings={row.split('|')[1].strip():list(map(float,row.split('|')[2:-1])) for row in contract.splitlines() if re.match(r'^\| (A|B|C|D|Pooled) \|',row)}
assert len(ceilings)==5
for trial in ['dev1','dev2','fresh1','fresh2','strong_competent_baseline','decoupled_or_static','standalone_bypass','r1_winner','nop','horizon_1','horizon_2','paired1']+['replicate'+str(i) for i in range(1,8)]:
    path=r/(trial+'.json')
    if not path.exists() or not path.stat().st_size:continue
    d=json.loads(path.read_text())
    for k,v in ceilings.items():
        assert v==[d['ceilings'][k][m] for m in 'origin spurious missed segregation review joint'.split()],trial
    print(trial,'ceilings verified')
p.write_text('''# Round 2 public handoff

One offline CPU task extends a family reanalysis pipeline. The contract defines the routine and focus interfaces, uncertain sample assignments, linked phase observations, repeated evidence review, projection and actual assay returns. It gives all numerical tolerances, resource limits and six losses for four cohorts and the pooled population. The single smoke case checks the routine interface only.

The image contains only seven environment files. The instruction and resource manifest complete the public surface. All task files were checked for personal and publication identifiers, source references, local paths, mirrors and binary content. The original MIT license retains the institutional copyright. Private controls, seed records, calibration logs and provenance are outside the image.

## Public SHA-256 digests relative to the task root

```text'''+manifest)
print(p.read_text())
