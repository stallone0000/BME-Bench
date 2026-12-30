"""Recompute every recorded reduction and compare test copies to the release."""
from pathlib import Path
import json, math, ast, hashlib, subprocess
root=Path(__file__).resolve().parents[1]
t=root.parents[1]/'tasks'/root.name
subprocess.run(['sha256sum','-c',str(root/'r2-freeze.sha256')],cwd=t,check=True)
source=(t/'tests/scans.py').read_text()
profiles=ast.literal_eval(ast.parse(source).body[1].value)
doc=(root/'PUBLIC-HANDOFF.md').read_text()
for i,profile in enumerate(profiles,1):
    assert f'| R{i:02} | '+' | '.join(map(str,(*profile,.94 if i==9 else .76)))+' |' in doc
for entry in doc.split('```text\n')[1].split('```')[0].splitlines():
    digest,path=entry.split()
    assert hashlib.sha256((t/path).read_bytes()).hexdigest()==digest
limits=[line.split() for line in (t/'tests/ceilings').read_text().splitlines()]
axes='Retained Censored Run Windows Change Cohort'.split()
def rms(entries):
    return math.sqrt(sum(v*v for v in entries)/len(entries))
runs=sorted((root/'repair').glob('verified-*'))
assert len(runs)==11
for d in runs:
    for file in (t/'tests').iterdir():
        expected=file.read_text()
        if d.name.split('-')[1].isdigit():
            expected=expected.replace('7112901+i',d.name.split('-')[1]+'+i')
        assert (d/'tests'/file.name).read_text()==expected
    record=json.loads((d/'result.json').read_text())
    cases=record['cases']
    if len(cases)<104:
        assert d.name in ['verified-nop','verified-standalone_bypass'] and record['counts']['fail']
        print(d.name,'early failure')
        continue
    scans=[c['errors'] for c in cases[:24]]
    rows=[[rms([x,y]) for x,y in zip(*scans[i:i+2])] for i in range(0,24,2)]
    rows.append([rms(v) for v in zip(*rows)])
    assert len(cases)==104 and cases[24]['passed'] and cases[-1]['passed']
    for i,(name,*values) in enumerate(limits):
        for j,limit in enumerate(values):
            case=cases[25+6*i+j]
            assert case['family']==name and case['name']==axes[j]
            assert case['ceiling']==float(limit)
            assert abs(case['error']-rows[i][j])<1e-14
            assert case['passed']==(rows[i][j]<=float(limit))
    print(d.name,'78 comparisons verified')
