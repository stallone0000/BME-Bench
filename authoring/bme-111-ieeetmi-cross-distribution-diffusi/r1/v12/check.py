"""Audit the final verification receipts. Requires only the standard library."""
from pathlib import Path
from statistics import mean
import json
root = Path(__file__).resolve().parent
margins = {}
def load(label):
    directory = root/label
    result = json.loads((directory/'results.json').read_text())
    log = dict(line.split() for line in (directory/'run.log').read_text().splitlines())
    reward = float(log['reward'])
    assert reward == float(all(row['pass'] for row in result['cases']))
    elapsed = int(log['elapsed_ns'])*1e-9
    scans = [c for c in result['cases'] if 'metrics' in c]
    assert len(scans)==12 and result['counts']['total']==38
    assert next(c for c in result['cases'] if c['name']=='worker')['pass']
    failed = {}
    axes = {}
    gates = [c for c in result['cases'] if 'limit' in c]
    for gate in gates:
        family,axis = gate['family'],gate['name']
        pooled = family=='pooled'
        values = [r['metrics'][axis] for r in scans if pooled or family==r['family']]
        assert len(values)==(12 if pooled else 3)
        actual = (mean if pooled else max)(values)
        assert abs(gate['value']-actual)<1.e-12
        if not gate['pass']:
            failed.setdefault(family,[]).append(axis)
        if axis not in axes: axes[axis]={}
        axes[axis]['pool' if pooled else 'max'] = ((mean if pooled else max)(r['metrics'][axis] for r in scans),gate['limit'])
    print(label,reward,round(elapsed,2),result['counts'],failed)
    if label.startswith(('oracle','timing')) or label in ('second','third','fourth'):
        assert reward==1
        if label.startswith('timing'):
            assert elapsed<600/4
        margins[label] = {}
        for axis,v in axes.items():
            for scope,(actual,limit) in v.items():
                margin = 1-actual/limit
                print(axis,scope,format(actual,'.9g'),limit,format(margin,'.2%'))
                margins[label][axis,scope] = margin
    else:
        assert reward==0
        if label=='strong_competent_baseline': assert len(set(failed)-{'pooled'})==4
    return scans
if __name__=='__main__':
    for label in ['lsqr_adapter','r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
        load(label)
    for label in ['oracle_dev','oracle_fresh']:
        assert load(label)==load(label+'_repeat')

    assert load('timing_dev')==load('oracle_dev')
    assert load('timing_fresh')==load('oracle_fresh')
    assert load('timing_second')==load('second')
    for name in ['third','fourth']:
        load(name)
    for k,dev in margins['oracle_dev'].items():
        validation = [margins[label][k] for label in ['oracle_fresh','second','third','fourth']]
        print(k,'dev',dev,'validation',validation,'worst validation',min(validation))
        assert .15 <= dev <= .24
        assert .15 <= min(validation) <= .24 and max(validation) <= .28
