from pathlib import Path
import json
a=Path(__file__).resolve().parents[1]
seed=json.loads((a/'seed_spec.json').read_text())
raw=Path('results')
def load(name):
    return json.loads((raw/(name+'.json')).read_text())

def vals(d,lock):
    if lock=='pooled':return d['pooled']
    return {m:max(x[m] for x in d['regimes'].values()) for m in d['regime_limits']}

def hr(d):
    return [100*(1-x/d[k+'_limits'][m]) for k in ['pooled','regime'] for m,x in vals(d,k).items()]

def fmt(v):
    return ' / '.join(f'{x:.4f}' for x in v.values())

def bad(d):
    return {r:[m for m,x in v.items() if x>d['regime_limits'][m]] for r,v in d.get('regimes',{}).items()}

def table(headers,rows):
    line=lambda r:'| '+' | '.join(map(str,r))+' |'
    out.extend(['',line(headers),line(['---']*len(headers)),*map(line,rows),''])

dev=load('final1')
fresh=load('validation1')
old=load('native-original')
legacy=load('new-legacy')
names=['final1','final2','validation1','validation2','native-final']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
strong=load(controls[-1])
for n in names:
    d=load(n)
    assert d['reward']==1 and d['counts']['pass']==38 and d['cnn_bilstm_forward_calls']==576
    assert d['output_sha256']==(fresh if 'validation' in n else dev)['output_sha256']
    assert d['pooled_limits']==dev['pooled_limits'] and d['regime_limits']==dev['regime_limits']
assert all(load(n)['reward']==0 for n in controls+['native-final-nop'])
assert all(load(n)['reward']==1 for n in ['native-original','native-final'])
assert len([x for x in bad(strong).values() if len(x)>=2])>=4
for n in ['native-original','native-final','native-final-nop']:
    info=json.loads((Path('jobs')/n/'result.json').read_text())
    assert info['stats']['n_errored_trials']==0
assert all(15<=x<=24 for d in [dev,fresh] for x in hr(d))
assert max(load(n)['walk_runtime_sec'] for n in names)<=120
assert min(load(n)['reward'] for n in names)==1
assert (raw/'new-legacy.log').read_text().splitlines()[0]=='1.0'
out=[Path('design.md').read_text()]
append=out.append
s=Path('fresh.seed').read_text().strip()
append(f'Fresh seed base **{s}**. All 288 field participants differ from development. Fixed boundary and repeatability probes are identical in both runs. SHA-256 covers the complete main-suite time and final force arrays in walk order as little-endian float64 values.')
table(['Run','Reward','Passed','Walk seconds','Peak RSS MiB','Forwards'],[[n,d['reward'],d['counts']['pass'],d['walk_runtime_sec'],d['peak_rss_mib'],d['cnn_bilstm_forward_calls']] for n in ['native-original']+names for d in [load(n)]])
for n,d in [('Dev',dev),('Fresh',fresh)]:
    append(f"- {n} output SHA-256 `{d['output_sha256']}`")
worst=max(load(n)['walk_runtime_sec'] for n in names)
append(f"""
Harbor 0.28.0 returned 1.0 on both the unchanged original B verifier and the final release, and 0.0 on the release nop. No Harbor exceptions occurred. The longest measured accuracy loop was {worst:.3f} s, giving {600/worst:.2f}× against the 600 s verifier timeout and {530/worst:.2f}× against the 530 s walk limit. The maximum observed verifier RSS was {max(load(n)['peak_rss_mib'] for n in names):.2f} MiB. The largest manual oracle cgroup peak was {max(int((raw/(n+'.log')).read_text().splitlines()[-1]) for n in names[:4])/2**20:.1f} MiB. Resource limits and interface constraints are hard guards, with no continuous accuracy credit.

## Accuracy locks

Headroom is 100 × (1 − error / limit). Worst means the maximum regime mean for each metric independently. All comparisons use unrounded numbers. Units follow the public contract.
""")
rows=[]
for lock in ['pooled','regime']:
    for m,lim in dev[lock+'_limits'].items():
        row=[lock,m,lim]
        for d in (dev,fresh):
            x=vals(d,lock)[m]
            row.extend([f'{x:.5f}',f'{100*(1-x/lim):.2f}%'])
        rows.append(row)
table(['Lock','Metric','Limit','Dev','Margin','Fresh','Margin'],rows)
append('All ten margins on each suite meet the 15–24% acceptance range. On the fresh suite, eight also meet the narrower 18–24% target. Pooled total load (16.69%) and worst bilateral (17.15%) fall short of that target. The thresholds remain as frozen before the draw. In the following tables, vectors read clock, bilateral, total, transfer, loading rate. Limits apply to each population independently, including all endpoint and lost rows.')
table(['Population','Development','Fresh'],[[r,fmt(v),fmt(fresh['regimes'][r])] for r,v in dev['regimes'].items()])
append('## Interface and safety checks')
append('All checks are binary. Fractional slack is undefined for exact equality and required edits. All runs passed the hard per-frame constraints on both forces, summed load, foot offsets and adjacent increments, including endpoints and missing rows. The two-sided accuracy computation covers every frame.')
table(['Check family','Dev','Fresh'],[[key]+[str(d['families'][key]['pass'])+' / '+str(d['families'][key]['pass']+d['families'][key]['fail']) for d in [dev,fresh]] for key in dev['families'] if not key.startswith('R')])
append('The complete results JSON files give per-check details, including the 128-row probe, array immutability, endpoint gaps, antipodal invariance and repeatability. The last two checks reported zero maximum deviations.')
append('## Historical regression checks')
append(f"""
The original 144-trial blind test produced pooled errors {fmt(old['pooled'])} and maxima {fmt(vals(old,'regime'))}. The original biased-beacon and combined clock errors are now {old['regimes']['R02_beacon_bias_bursts']['clock']:.4f} and {old['regimes']['R12_combined_adversarial']['clock']:.4f} ticks. The asymmetric total error is {old['regimes']['R08_asymmetric_limp']['total']:.4f}% BW. The historical 12409761 regression suite ran through the unchanged private check.py and phantom.py in Docker. Its reward was 1.0, with physical bounds {legacy['bounds']}. These historical comparisons use the old ceilings and are separate from the new acceptance population.
""")
rows=[]
for k,seq in [('pooled',legacy['pooled']),('regime',map(max,zip(*legacy['metrics'])))]:
    for (m,lim),x in zip(old[k+'_limits'].items(),seq):
        rows.append([k,m,lim,f'{x:.5f}',f'{100*(1-x/lim):.2f}%'])
table(['Legacy lock','Metric','Old limit','Error','Margin'],rows)
append('## Negative controls')
append("""
Private files live in `a-controls/`. The nop leaves both starters intact after smoke. The standalone script implements a back-only load proxy outside the instrument. Neither makes the required edits and both fail before scoring. The decoupled and strong controls use the two function bodies from Role B’s respective checks, installed through the same region installer as the oracle. The former interpolates beacons and fits an affine prior calibration. The latter fits Tukey-weighted clock curves and uses low-pass, multi-lag ridge on all IMUs and priors with a physical projection. Both numerical controls complete the full suite.
""")
table(['Control','Reward','Pass / fail','Pooled errors','Failed regimes','Failed pooled metrics'],[[n,d['reward'],str(d['counts']['pass'])+' / '+str(d['counts']['fail']),fmt(d['pooled']) if 'pooled' in d else 'not scored',sum(map(bool,bad(d).values())) if 'pooled' in d else 'not scored',', '.join(m for m,x in d.get('pooled',{}).items() if x>d['pooled_limits'][m]) or '—'] for n in controls for d in [load(n)]])
table(['Strong control population','Errors','Missed limits'],[[r,fmt(v),', '.join(bad(strong)[r]) or '—'] for r,v in strong['regimes'].items()])
append('## Handoff')
append('The public manifest was regenerated after scanning public text and binary content for identifying strings. The original MIT attribution stays with the private solution. The previous reports are historical evidence. The new measurements cover the indicated cohorts and do not guarantee the same margins for every possible seed or for physical patients.')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
print([hr(d) for d in (dev,fresh)])
if __name__=='__main__':
    miss=bad(strong)
    status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
                repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
                real_system_mechanisms=[
                    'Quaternion IMU frame conversion and calibration-informed foot clock alignment',
                    'Frozen upstream CNN-BiLSTM inference on overlapping windows of both walks',
                    'Three-site inertial load estimation and direction-specific bilateral transfer recovery'],
                wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(bool(v) for v in miss.values()),
                strong_baseline_multiple_axis_failures=sum(len(v)>=2 for v in miss.values()),
                harbor_oracle_reward=load('native-final')['reward'],harbor_nop_reward=load('native-final-nop')['reward'],
                original_blind_oracle_reward=old['reward'],hidden_checks=dev['counts']['total'],
                unseen_seed=int(s),walks_per_suite=288,oracle_verify_sec=load('native-final')['walk_runtime_sec'],
                headroom_pct={name:dict(zip([k+'_'+m for k in ('pooled','worst') for m in dev['pooled']],map(lambda x:round(x,3),hr(d)))) for name,d in [('development',dev),('unseen',fresh)]})
    (a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
