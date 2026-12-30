"""Recompute every lock from the saved cohort records and check release evidence."""
import json, hashlib, re, sys
from pathlib import Path
here=Path(__file__).resolve().parent
auth=here.parent
root=auth.parents[1]
task=root/'tasks'/auth.name
def read(name):
    d=here/'results'/name
    r=json.loads((d/'results.json').read_text())
    assert float((d/'reward.txt').read_text())==r['reward']
    assert 'grader_fatal' not in r['families'] and 'grader_runtime' not in r['families']
    return r

def fidelity(d):
    return {k:v for k,v in d['metrics'].items() if k!='resource'}

def locks(d):
    for key,m in fidelity(d).items():
        values=[c[key] for c in d['cohorts']]
        for kind,val in [('pooled',sum(values)/len(values)),('worst',max(values))]:
            cap=m[kind+'_ceiling']
            assert abs(m[kind]-val)<1e-13
            assert m[kind+'_pass']==(val<=cap)
            yield key,kind,cap,val,100*(1-val/cap)

def failed_regimes(d):
    return [c['cohort_id'] for c in d['cohorts'] if any(
        c[key]>v['worst_ceiling'] for key,v in fidelity(d).items())]

def check():
    for line in (here/"controls.sha256").read_text().splitlines():
        expected,path=line.split()
        assert hashlib.sha256((auth/path).read_bytes()).hexdigest()==expected
    files=(here/'frozen.sha256').read_text().splitlines()
    for line in files:
        expected,path=line.split()
        assert hashlib.sha256((task/path).read_bytes()).hexdigest()==expected
    pub=[task/p for p in ('instruction.md','task.toml')]+list((task/'environment').iterdir())
    assert len(pub)==8
    for p in pub:
        assert p.is_file() and not p.is_symlink()
        assert not re.search(r'(?i)(doi\.org|arxiv|github|scdiffusion|bioRxiv|nature commun|shiqilong|hongyisen|spark-7873|/home/|/data/shared|modelscope|hf-mirror|https?://|991783|57100)',p.read_text())
    assert (here/'fresh/cohorts.py').read_text()==(task/'tests/cohorts.py').read_text().replace('seed=5710','seed='+(here/'fresh-seed').read_text().strip())
    for name in ('test.sh','grade.py','LICENSE'):
        assert (here/'fresh'/name).read_bytes()==(task/'tests'/name).read_bytes()
    j=root/'synth/harbor-jobs/bme-sol-bme-238-naturecommun-mul-r0-a1-1798638201/bme-238-naturecommun-multi-modal__YHUNHAd'
    original=json.loads((j/'verifier/results.json').read_text())
    assert read('reproduction')['cohorts']==original['cohorts']
    assert read('reproduction')['reward']==original['reward']==1
    assert read('pilot')['cohorts']==read('dev')['cohorts']
    assert read("fresh_repeat")["cohorts"]==read("fresh")["cohorts"]
    assert read('pilot_strong')['cohorts']==read('strong_competent_baseline')['cohorts']
    for name in ('dev','fresh','fresh_repeat','r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop'):
        d=read(name)
        ok=name in ('dev','fresh','fresh_repeat')
        assert d['reward']==int(ok) and d['counts']['total']==26
        assert fidelity(d).keys()==fidelity(read('dev')).keys()
        for key,m in fidelity(d).items():
            for lock in ('pooled_ceiling','worst_ceiling'):
                assert m[lock]==read('dev')['metrics'][key][lock]
        if name in ('nop','standalone_bypass'):
            assert not d['families']['sparse_operator_and_jacobian_fidelity']['passed']
            print(name,d['reward'],d['counts'])
            continue
        assert len(d['cohorts'])==12
        assert all(c['n_cells']==c['struct_pass']==c['sparse_pass']==c['decoder_pass']==64 for c in d['cohorts'])
        assert all(c['passed'] for c in d['cases'] if not c['name'].endswith('_sla'))
        rows=list(locks(d))
        assert len(rows)==12
        if ok:
            rss=d['metrics']['resource']
            rooms=[row[-1] for row in rows]+[100*(1-rss['est_total_peak_rss_mib']/rss['limit_mib'])]
            print(name,d['reward'],d['counts'],min(rooms),max(rooms),600/d['elapsed_sec'])
            assert min(rooms)>=15 and max(rooms)<=24 and d['elapsed_sec']<=150
        else:
            failed=failed_regimes(d)
            print(name,d['reward'],d['counts'],failed)
            assert len(failed)>=4 and any(row[-1]<0 for row in rows)
    print('Release audit passed')

if __name__=='__main__':
    check()
