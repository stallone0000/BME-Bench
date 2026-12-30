"""Validate frozen task and private Docker evidence. Run from the authoring directory."""
from pathlib import Path
import json, re, hashlib, ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
runs=a/'runs'
axes=('increment','direct','indirect','contrast','bridge')
modes=('r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop')

def read_result(key):
    s=(runs/(key+'.log')).read_text()
    d=json.JSONDecoder().raw_decode(s[s.index('{\n  "'):])[0]
    assert d['reward']==float(re.search(r'^reward=(.*)$',s,re.M)[1])
    if key.endswith('archive'): return d
    d['wall']=int(re.search(r'^elapsed_ns=(.*)$',s,re.M)[1])/1e9
    d['memory']=int(re.search(r'^peak=(.*)$',s,re.M)[1])/2**20
    d['values']={c['name']:c['metrics'] for c in d['cases'] if 'value' in c['metrics']}
    return d

def verify_integrity():
    for line in (runs/'freeze.sha256').read_text().splitlines():
        digest,f=line.split()
        assert hashlib.sha256((t/f).read_bytes()).hexdigest()==digest
    for line in (a/'a-controls/r1_winner/SHA256SUMS').read_text().splitlines():
        digest,f=line.split()
        assert hashlib.sha256((a/'a-controls/r1_winner'/f).read_bytes()).hexdigest()==digest
    tree=ast.parse((t/'tests/verify_submission.py').read_text())
    limits=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and n.targets[0].id=='LIMITS')
    contract=(t/'environment/CONTRACT.md').read_text().split('|---|---:|---:|---:|---:|\n')[1]
    for index,line in enumerate(contract.splitlines()[:5]):
        assert [float(x) for x in line.split('|')[2:-1]]==[limits[k][index] for k in ('pooled','standard','retention','exchange')]
    for i in range(5):
        assert limits['pooled'][i]<min(l[i] for k,l in limits.items() if k!='pooled')
    assert 'interface OK' in (runs/'validate-dev-smoke.log').read_text()

def print_table(head):
    print('| '+' | '.join(head)+' |')
    print('|---|'+'---:|'*(len(head)-1))

def summarize():
    verify_integrity()
    all_hr=[]
    binding=[]
    results={}
    seeds={}
    for suite in ('dev','fresh'):
        seeds[suite]=int((a/(suite+'.seed')).read_text())
        print('###',suite,'seed',seeds[suite],'\n')
        d=read_result('oracle-'+suite+'-final')
        for label in ('final','repeat'):
            key='oracle-'+suite+'-'+label
            x=read_result(key)
            assert x['reward']==1 and x['counts']['pass']==45 and len(x['values'])==35
            assert x['values']==d['values'] and x['output_sha256']==d['output_sha256']
            assert x['memory']<3072 and x['wall']<=150
            results[key]=x
        print_table(['Regime','Increment','Direct','Indirect','Contrast','Bridge'])
        regimes=[k for k,v in d['families'].items() if v['total']==6]
        assert len(regimes)==6
        for group in regimes+['pooled']:
            row=[d['values'][group+'_'+axis] for axis in axes]
            print('|',group,'|',' | '.join(f"{m['value']:.7f} ({m['headroom_pct']:.2f}%)" for m in row),'|')
            all_hr.extend(m['headroom_pct'] for m in row)
        for axis in axes:
            binding.extend([d['values']['pooled_'+axis]['headroom_pct'],min(d['values'][g+'_'+axis]['headroom_pct'] for g in regimes)])
        print('\nSHA-256 of the complete output stream on both runs is `'+d['output_sha256']+'`.\n')
    assert min(binding)>=15 and max(binding)<=24 and min(all_hr)>=15 and max(all_hr)<=28
    print(f"Across 70 margins the full range is {min(all_hr):.3f}% to {max(all_hr):.3f}%. Pooled and tightest regime margins range from {min(binding):.3f}% to {max(binding):.3f}%.\n")
    print_table(['Oracle','Passed','Wall s','Budget / wall','Worker MiB','Cgroup MiB'])
    for key,x in results.items():
        print(f"| {key} | 45/45 | {x['wall']:.3f} | {600/x['wall']:.2f}× | {x['cases'][-1]['metrics']['worker_mib']:.1f} | {x['memory']:.1f} |")
    archived=read_result('r1_winner-archive')
    assert archived['reward']==1 and archived['counts']['pass']==17
    print(f"\n## Control results\n\nThe unchanged restored solver earned 1.0 on all 17 archived checks in {archived['elapsed_sec']:.2f} s. All five controls below used the frozen Round 2 dev suite.\n")
    print_table(['Candidate','Passed','Reward','Regimes missed','Pooled misses','Wall s'])
    controls={}
    for name in modes:
        x=controls[name]=read_result(name+'-dev-final')
        assert x['reward']==0 and x['cases'][-1]['passed']
        families=x['families']
        regimes=[v for k,v in families.items() if v['total']==6]
        failed=sum(v['fail']>=1 for v in regimes)
        if name=='strong_competent_baseline':
            assert len(regimes)==6 and failed>=4 and x['counts']['total']==45
            nfailed=failed
        if name=='r1_winner':
            assert families['washout']['fail']==5
        c=x['counts']
        pooled=str(families['pooled']['fail'])+'/5' if 'pooled' in families else '—'
        cases=f'{failed}/{len(regimes)}' if regimes else '—'
        print(f"| `{name}` | {c['pass']}/{c['total']} | 0.0 | {cases} | {pooled} | {x['wall']:.3f} |")
    print()
    print_table(['Candidate and scope',*axes])
    for name in modes[:3]:
        values=controls[name]['values']
        for reg in ['washout','pooled']:
            if reg+'_increment' not in values: continue
            row=[values[reg+'_'+m] for m in axes]
            print('|',name,reg,'|',' | '.join(f"{m['value']:.7f}" for m in row),'|')
            if name=='r1_winner' or reg=='pooled':
                print('|',reg,'limits |',' | '.join(f"{m['limit']:.5f}" for m in row),'|')
    x=max(r['wall'] for r in results.values())
    report=dict(oracle_seeds=seeds,oracle_reward=1.,oracle_clean_runs=4,checks_passed_per_run=45,
                wrong_controls_failed=5,strong_baseline_failed_regimes=nfailed,
                control_rewards={k:v['reward'] for k,v in controls.items()},archived_winner_reward=archived['reward'],
                binding_headroom_pct=[round(f(binding),3) for f in (min,max)],
                all_margins_pct=[round(f(all_hr),3) for f in (min,max)],
                slowest_verification_sec=round(x,4),runtime_factor=round(600/x,2),
                peak_oracle_mib=round(max(v['memory'] for v in results.values()),2))
    (runs/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':summarize()
