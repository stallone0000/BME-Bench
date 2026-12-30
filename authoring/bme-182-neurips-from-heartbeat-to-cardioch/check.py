"""Audit the frozen tasks, raw Docker results and actual contract together."""
from stats import *
import hashlib
from statistics import mean
from itertools import chain
import re
a=root.parents[1]
t=a.parents[1]/'tasks'/a.name
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
controls=('r1_winner','strong_competent_baseline','equilibrium','decoupled_or_static','standalone_bypass','nop')
def decisions(r):
    return [c['name'] for c in r['cases'] if not c['passed']]
def binding(r):
    m=margins(r)
    return m[-1]+[min(c) for c in zip(*m[:-1])]
def verify(run='gate'):
    winner=a/'a-controls/r1_winner'
    for line in (winner/'replay.log').read_text().splitlines()[-3:]:
        path,digest=line.split()
        assert sha(winner/path)==digest
    archive=result('archive')
    assert archive['metrics']==json.loads((winner/'harbor-results.json').read_text())['metrics']
    assert archive['reward']==1 and archive['counts']['pass']==64
    print('Archived trial exactly reproduced')
    files={str(p.relative_to(t)):sha(p) for p in t.rglob('*') if p.is_file()}
    assert files=={line.split()[1][2:]:line.split()[0] for line in (root/(run+'.sha256')).read_text().splitlines()}
    manifest=re.findall(r'^([0-9a-f]{64})  (.+)$',(a/'PUBLIC-HANDOFF.md').read_text(),re.M)
    assert len(manifest)==8 and all(files[p]==h for h,p in manifest)
    contract=(t/'environment/CONTRACT.md').read_text()
    table=[[x.strip() for x in line.split('|')[1:-1]] for line in contract.splitlines() if re.match(r'^\| (\d{3}|Pooled) ',line)]
    assert len(table)==7
    limits=[[float(x) for x in row[1:]] for row in table]
    assert all(x<mean(y) for x,y in zip(limits[-1],zip(*limits[:-1])))
    print('All file bytes match. All pooled ceilings are strictly below mean local ceilings')
    def get(n):
        r=result(run+'_'+n)
        path=root/(run+'_'+n)
        assert float((path/'verifier/reward.txt').read_text())==r['reward']
        seed=(a/'fresh_seed').read_text().strip() if 'fresh' in n else '618433179325'
        log=(path/'log').read_text()
        assert 'seed='+seed in log
        assert r['reward']==float(n not in controls)
        if n=='nop':
            assert 'NotImplementedError' in r['fatal_error']
            return r
        assert r['fatal_error'] is None and r['counts']['total']==64
        assert matrix(r)[1]==limits
        assert [int(x['tp']) for x in r['metrics']['regimes'].values()]==[int(x[0]) for x in table[:-1]]
        assert r['resources']['elapsed_sec']<570
        assert r['resources']['total_vmhwm_mib']<=2160
        for test in r['cases']:
            if test['name'].startswith('metric_') or test['name'].startswith('pooled_'):continue
            if n=='standalone_bypass' and test['name']=='encoder_prefix_preserved':continue
            assert test['passed'],(n,test)
        if n in controls:
            if n=='standalone_bypass':
                assert decisions(r)==['encoder_prefix_preserved']
            else:
                assert len(failed(r))>=4
        else:
            h=list(chain.from_iterable(margins(r)))
            print(n,'all margins',min(h),max(h),'binding',min(binding(r)),max(binding(r)),
                  'speed',570/r['resources']['elapsed_sec'])
            assert min(h)>=15 and max(h)<=28
            assert max(binding(r))<=24 and r['resources']['elapsed_sec']<=570/4
            assert 15<=100*(1-r['resources']['total_vmhwm_mib']/2160)<=24
        return r
    jobs={n:get(n) for n in ['dev1','dev2','fresh1','fresh2',*controls]}
    for seed in ['dev','fresh']:
        assert jobs[seed+'1']['metrics']==jobs[seed+'2']['metrics']
    assert jobs['dev1']['metrics']!=jobs['fresh1']['metrics']
    assert jobs['dev1']['metrics']==jobs['standalone_bypass']['metrics']
    assert len(decisions(jobs['r1_winner']))==42
    for n,r in jobs.items():
        print(n, r['reward'],r['counts'], len(failed(r)))
    return jobs

if __name__=='__main__':verify()
