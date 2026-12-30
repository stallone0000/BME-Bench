"""Fail closed when any acceptance condition is missing from the Docker logs."""
from assess2 import *
from itertools import chain
seeds = ['dev','validation']
controls = ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
aliases={'dev-proof':'dev-final','dev-repeat':'dev-cross'}
lim=limits()
assert len(lim)==10
source=json.loads((base/'seed_spec.json').read_text())
ref=read('dev-final')['summary_metrics']['limits']
assert lim==[v for d in ref.values() for v in (d['pooled'],d['worst'])]
def checked(label,expected):
    d=read(label)
    assert d['reward']==expected and d['counts']['total']==43,(label,d['counts'])
    assert d['summary_metrics']['limits']==ref
    if expected:
        assert d['summary_metrics']['elapsed_sec']<=150
        assert len(cons(d))==12 and max(cons(d))<=2e-8
        assert len(errors(d))==10
        assert all(15<=v<=24 for v in evaluate(d,lim)),(label,evaluate(d,lim))
    return d
runs={s+'-'+p:checked(aliases.get(s+'-'+p,s+'-'+p),1) for s in seeds for p in ('proof','repeat')}
for s in seeds:
    a,b=[runs[s+'-'+p] for p in ('proof','repeat')]
    def all_scores(d):
        return [{k:v for k,v in case['metrics'].items() if k!='elapsed_sec'}
                for case in d['cases'] if case['family'].startswith('regime_') or case['family']=='conservation']
    assert all_scores(a)==all_scores(b)
    assert errors(a)==errors(b)
for key in ['validation-proof','validation-repeat']:
    assert (log/key/'generator.py').read_text()==(task/'tests/hidden_phantoms.py').read_text().replace('741235',(log/'validation.seed').read_text().strip())
bad={k:checked(aliases.get(k,k),0) for k in controls}
winner=bad['r1_winner']
assert len(cons(winner))==12 and min(cons(winner))>2e-8
linear=[v for c in winner['cases'] if c['family']=='conservation' for key,v in c['metrics']['details'].items() if 'dipole' not in key]
assert len(linear)==84 and max(linear)<2e-8
strong=bad['strong_competent_baseline']
reg=set(fails(strong,lim))
assert len(reg)>=4 and max(cons(strong))<2e-8
assert all(d['families']['differentiable_readout']['pass']==7 for d in list(bad.values())[:3])
archive=read('archive-blas')
original=json.loads(next((base.parents[1]/'synth/harbor-jobs').glob('*198*1798623825/*__ZhK2reo/verifier/results.json')).read_text())
assert archive['reward']==1 and original['reward']==1
replay_delta=max(abs(x-y) for x,y in zip(errors(archive),errors(original)))
assert replay_delta < 1e-12
times={k:d['summary_metrics']['elapsed_sec'] for k,d in runs.items()}
margins=list(chain.from_iterable(evaluate(d,lim) for d in runs.values()))
status={
 'status':'ready_for_b','round':2,'task_id':base.name,'subdomain':'T11_BHI','stack':'neuro-signal','gpu_required':False,
 'repo_url':source['repo_url'],'commit_sha':source['head_sha'],
 'real_system_mechanisms':['Registered CT, delayed exchange and irreversible uptake after pooling',
 'Sixteen signed moment constraints on shared two-track slots','Differentiable multiscale reads and five dual quality limits'],
 'dev_seed':741235,'fresh_seed':int((log/'validation.seed').read_text()),
 'oracle_rewards':{aliases.get(k,k):d['reward'] for k,d in runs.items()},'control_rewards':{k:d['reward'] for k,d in bad.items()},
 'wrong_controls_failed':5,'strong_baseline_failed_regimes':len(reg),'hidden_checks':43,
 'oracle_max_sec':max(times.values()),'runtime_headroom_factor':round(600/max(times.values()),3),
 'oracle_seconds':{aliases.get(k,k):t for k,t in times.items()},
 'quality_margin_order':[k+'_'+s for k in ref for s in ('pooled','worst')],
 'headroom_pct':[round(min(margins),4),round(max(margins),4)],'r1_archive_reward':1.0,
 'margins_by_run_pct':{aliases.get(k,k):[round(m,5) for m in evaluate(d,lim)] for k,d in runs.items()}}
print(json.dumps(status,indent=2))
