"""Regrade the additional Role B control after tightening three offline caps.

The archived report stays untouched. Detector and physics were frozen for this
run. An unchanged live gate is essential because it determines CLI eligibility.
"""
from verify import *
def comparison():
    p=Path('results/bstrong')
    assert (p/'end.txt').is_file()
    assert (p/'image.txt').read_bytes()==Path('second/dev1/image.txt').read_bytes()
    for line in (p/'inputs.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        source=Path(name)
        if source.parent.name=='tests':
            source=Path('second/tests',source.name)
        assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
    def without_caps(text):
        return text[:text.index('LIMITS_MEAN =')]+text[text.index('def scan_limit('):]
    assert without_caps((t/'tests/run_verifier.py').read_text())==without_caps(Path('second/tests/run_verifier.py').read_text())
    for name in ('phantom_sim.py','test.sh','worker_runner.py'):
        assert (t/'tests'/name).read_bytes()==Path('second/tests',name).read_bytes()
    before=tables(json.loads(Path('second/limits.json').read_text()))
    assert all(before[group].get('preview_peak5')==vals.get('preview_peak5') for group,vals in cap.items())
    assert before['LIMITS_MEAN']==cap['LIMITS_MEAN']
    d=json.loads((p/'logs/verifier/results.json').read_text())
    assert d['counts']['total']==19 and d['reward']==0.0
    summary={}
    for c in d['cases'][4:16]:
        row=c['metrics']
        ceilings={k:limit(cap,k,row) for k in keys}
        checks={k:row[k]<=v for k,v in ceilings.items() if k in row}
        assert checks['preview_peak5']==c['checks']['sla_preview_peak5']
        summary[c['id']]=dict(ceilings=ceilings, checks=checks)
        if checks['preview_peak5']:
            assert len(checks)==6
            assert c['passed']==(all(checks.values()) and all(v for k,v in c['checks'].items() if not k.startswith('sla_')))
    assert not all(x['checks']['preview_peak5'] for x in summary.values())
    assert d['cases'][-3]['checks']['pooled_preview_peak5'] is False
    Path('bstrong-regrade.json').write_text(json.dumps(summary,indent=2)+'\n')
    return d
if __name__=='__main__':
    print(comparison()['counts'])
