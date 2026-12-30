"""Mechanical receipt checks for the round-one handoff."""
import re
import hashlib
import json
from pathlib import Path

a = Path(__file__).resolve().parent
root = a.parents[1]
t = root/'tasks'/a.name
def read(mode):
    folder=a/'logs'/mode
    d=json.loads((folder/'results.json').read_text())
    assert d['summary']['reward'] == float((folder/'reward.txt').read_text())
    return d
def scores(d):
    return [{k:r[k] for k in d['summary']['pooled']} for r in d['summary']['scans']]
def misses(d):
    return [k for k,v in d['families'].items() if k.startswith('regime_') and v['fail']]

oracle = ['dev-proof1','dev-proof2','holdout1','holdout2','pilot-proof','fresh-proof']
timed = ['dev-serial','holdout-serial']
controls = ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
if __name__=='__main__':
    prior = json.loads(next(root.glob("synth/harbor-jobs/*198*9073/*__*/verifier/results.json")).read_text())
    assert scores(read("archive")) == scores(prior)
    assert read("archive")['summary']['reward'] == prior['summary']['reward'] == 1.
    print('Winner replay matches 48 archived study errors exactly.')
    for name in controls:
        d = read(name)
        assert d['summary']['reward']==0. and 'runtime_crash' not in d['families']
        print(name,d['counts'],d['summary']['reward'],misses(d))
        if name in controls[:3]:
            assert len(scores(d))==12
            assert d['families']['differentiable_readout_autograd']['pass']==8
            assert d['families']['integrity_anti_bypass']['fail']==0
        if name=='r0_winner':
            assert len(misses(d))==6
            assert d['families']['global_pooled_and_worst_slas']['fail']==10
            assert d['families']['track_conservation']['fail']==12
        if name=='strong_competent_baseline':
            assert len(misses(d))>=4 and d['families']['track_conservation']['pass']==12
    for name in oracle+timed:
        d=read(name)
        s=d['summary']
        assert d['counts']['pass']==52 and s['reward']==1. and s['elapsed_sec'] <= 600.
        if name in timed:
            assert s['elapsed_sec'] <= 150.
        margins=[100*(1-c['details']['value']/c['details']['limit']) for c in d['cases']
                 if c['family']=='global_pooled_and_worst_slas']
        assert len(margins)==10
        print(name,d['counts'],s['reward'],min(margins),max(margins),600/s['elapsed_sec'])
        assert min(margins)>=15 and max(margins)<=24
    for cohort in ['dev-proof','holdout']:
        assert scores(read(cohort+'1'))==scores(read(cohort+'2'))
    assert scores(read('dev-serial'))==scores(read('dev-proof1'))
    assert scores(read('holdout-serial'))==scores(read('holdout1'))
    assert scores(read('dev-proof1'))!=scores(read('holdout1'))
    for r,seed in [('holdout1','holdout'),('holdout2','holdout'),('holdout-serial','holdout'),('fresh-proof','fresh'),('pilot-proof','pilot')]:
        assert (a/'logs'/r/'generator.py').read_text()==(t/'tests/clinical_phantoms.py').read_text().replace(
            'DEV_SEED = 72503','DEV_SEED = '+(a/'logs'/f'{seed}.seed').read_text().strip())
    for p in [a/'logs/final.freeze.sha256', a/'a-controls/r0_winner/SHA256SUMS']:
        for line in p.read_text().splitlines():
            digest,relative = line.split()
            assert hashlib.sha256((p.parent/relative).read_bytes()).hexdigest()==digest
    contract=(t/'environment/CONTRACT.md').read_text()
    limits=[(float(x),float(y)) for x,y in re.findall(r'\| (0\.\d+) \| (0\.\d+) \|',contract)]
    assert len(limits)==5
    for mode in oracle+controls[:3]:
        global_cases=[c for c in read(mode)['cases'] if c['family']=='global_pooled_and_worst_slas']
        assert [c['details']['limit'] for c in global_cases]==[v for pair in limits for v in pair]
        for k,(pl,wl) in zip(read(mode)['summary']['pooled'],limits):
            vals=[row[k] for row in scores(read(mode))]
            assert sum(vals)/12==read(mode)['summary']['pooled'][k]
            assert max(vals)==read(mode)['summary']['worst'][k]
    print('PASS')
