"""Check the frozen evidence and produce the engineering record."""
import ast, hashlib, json, pathlib, sys
r=pathlib.Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (r/'frozen.sha256').read_text().splitlines():
    digest,path=line.split()
    assert sha(t/path)==digest
defs={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse((t/'tests/verify.py').read_text()).body if isinstance(n,ast.Assign) and n.targets[0].id in ['POOLED_CEILINGS','REGIME_CEILINGS','BASE_SEED']}
limits=[defs['POOLED_CEILINGS'],defs['REGIME_CEILINGS']]
metrics=list(limits[0])
fresh=int((r/'unseen_seed').read_text())
assert int(sha(a/'PUBLIC-HANDOFF.md')[:8],16)==fresh
def read(name):
    task=r/name
    d=json.loads((task/'results.json').read_text())
    d['reward']=float((task/'reward.txt').read_text())
    if name!='replay':
        tm,seed=(r/(name+'.time')).read_text().splitlines()
        d['wall_sec']=float(tm.split()[0])
        d['seed']=int(seed.split()[-1])
    return d
def worst(s):
    return {m:max(g[m] for g in s['regimes'].values()) for m in metrics}
def margins(s):
    return [{m:100*(1-values[m]/bound[m]) for m in metrics}
            for values,bound in zip([s['pooled'],worst(s)],limits)]
def fails(s):
    return {k:[m for m in metrics if g[m]>limits[1][m]] for k,g in s.get('regimes',{}).items()}
def table(head,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [head,['---']*len(head)]+rows)
def numbers(row):
    return [f'{row[m]:.6f}' for m in metrics]
def passed(d):
    return f"{d['counts']['pass']}/{d['counts']['total']}"
def inspect(name):
    d=read(name)
    s=d['summary']
    print(name,passed(d),d['reward'],d.get('wall_sec'))
    if 'pooled' in s:
        print('pooled',*numbers(s['pooled']))
        print('worst',*numbers(worst(s)))
        print('margin',[[round(v,3) for v in c.values()] for c in margins(s)])
        print('failed axes',list(map(len,fails(s).values())))
if len(sys.argv)>1:
    for name in sys.argv[1:]:
        if (r/(name+'.time')).exists():inspect(name)
    sys.exit()
assert read('replay')['reward']==1 and '40/40'==passed(read('replay'))
assert 'max difference 0.0' in (r/'bypass-equivalence.log').read_text()
match=json.loads((r/'replay-match.json').read_text())
for path,digest in match['sha256'].items():
    assert sha(a/'a-controls/r1_winner'/path)==digest
oracle={}
runtime=[]
stats={}
for label,seed in [('dev',defs['BASE_SEED']),('unseen',fresh)]:
    for i in [1,2]:
        name=f'oracle_{label}_{i}'
        inspect(name)
        d=read(name)
        s=d['summary']
        assert d['seed']==seed and d['reward']==1 and d['counts']['fail']==0 and passed(d)=='37/37'
        assert d['wall_sec']<=300 and s['peak_rss_mib']<=3072
        assert all(15<=v<=24 for lock in margins(s) for v in lock.values())
        assert all('0.000e+00' in x['detail'] for x in d['cases'] if x['family']=='zero_lookahead' or x['name']=='order_independent_determinism')
        if i==1:
            stats[label]=s
        for field in ['outputs_sha256','regimes','pooled','max_span_err']:
            assert s[field]==stats[label][field]
        oracle[name]={'seed':seed,'reward':d['reward'],'cases':passed(d),'elapsed_sec':s['elapsed_sec'],'wall_sec':d['wall_sec'],'timeout_factor':round(1200/d['wall_sec'],3),'peak_rss_mib':s['peak_rss_mib'],'outputs_sha256':s['outputs_sha256']}
        runtime.append([label,seed,i,passed(d),s['elapsed_sec'],d['wall_sec'],f"{1200/d['wall_sec']:.2f}×",s['peak_rss_mib'],f"{s['max_span_err']:.3e}"])
controls={}
details={}
rows=[]
for ctrl in ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','voxel_cauchy']:
    d=read('ctrl_'+ctrl)
    s=d['summary']
    assert d['reward']==0 and d['seed']==defs['BASE_SEED']
    failed={k:v for k,v in fails(s).items() if v}
    controls[ctrl]=d['reward']
    details[ctrl]={'cases':passed(d),'failed_regimes':failed,'failed_checks':[c['name'] for c in d['cases'] if not c['passed']]}
    if ctrl=='strong_competent_baseline':
        assert sum(len(v)>=2 for v in failed.values())>=4
        assert all(c['passed'] for c in d['cases'] if 'metrics' not in c and not c['name'].startswith('pooled'))
    if ctrl=='r1_winner':
        assert len(failed)==6 and d['families']['zero_lookahead']['fail']>0
    rows.append([ctrl,d['reward'],passed(d),str(len(failed))+'/6' if 'regimes' in s else 'integrity stop',*(numbers(s['pooled']) if 'pooled' in s else ['—']*6)])
assert (r/'cleanup.log').exists() and 'tag absent' in (r/'cleanup.log').read_text()
seed=json.loads((a/'seed_spec.json').read_text())
data=dict(status='ready_for_b',round=2,task_id=a.name,subdomain='T07_NRE',stack='neuro-signal',platform='linux/arm64',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
 real_system_mechanisms=['Shifted 4D windows, trailing redundancy selection, patch expansion and regional connectivity','Zero-lookahead inference with drift, unknown motion, B0 and Jacobian modulation','Moving RF excitation and persistent spoiled magnetization through missing frames','Paired slice leakage before log conversion with conserved total intensity and uncertain calibration','Six pooled and six worst-regime ceilings across 576 clips'],
 archived_replay_reward=1.0,r1_winner_reward=controls['r1_winner'],r1_winner_failed_regimes=len(details['r1_winner']['failed_regimes']),controls=controls,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(details['strong_competent_baseline']['failed_regimes']),oracle_reward=1.0,oracle_repeat_exact_match=True,oracle_runs=oracle,min_timeout_factor=min(x['timeout_factor'] for x in oracle.values()),headroom_pct={label:dict(zip(['pooled','worst_regime'],margins(s))) for label,s in stats.items()},anonymity_clean=True,docker_tag_removed=True,evidence_dir='r2')
(r/'control_checks.json').write_text(json.dumps(details,indent=2)+'\n')
axis=['BOLD','Amplitude','Temporal','Connectivity','Echo','Peak']
locks=[]
for i,title in enumerate(['Pooled','Worst regime']):
    for key,label in zip(metrics,axis):
        row=[title,label,limits[i][key]]
        for s in stats.values():
            sc=[s['pooled'],worst(s)][i]
            row.extend([f'{sc[key]:.6f}',f'{margins(s)[i][key]:.2f}%'])
        locks.append(row)
sim=read('ctrl_r1_winner')
cross=read('ctrl_strong_competent_baseline')
regime_rows=[]
for k in stats['dev']['regimes']:
    regime_rows.append([k,*numbers(stats['dev']['regimes'][k]),len(fails(sim['summary'])[k]),len(fails(cross['summary'])[k])])
intro=f"""# Role A engineering report · Round 2

**{a.name}** · T07_NRE · neuro-signal · linux/arm64 · CPU

## Archived replay and structural changes

The original solver made a robust rolling Gaussian fit, used two subsequent frames and incorporated each retired readout into a prior. Its spatial operator included motion, susceptibility, timing and drift. I reconstructed the winning module and decoder edit from the recorded writes and patches of trial `{match['trial']}`. The files are in `a-controls/r1_winner/`. The archived replay earned 1.0 on 40/40 checks. All 72 regime cells and six pooled values equal the original trial at full precision. See `r2/replay-match.json` and `r2/replay/`.

The interface and all old calibration fields survive. Each frame now commits on arrival. RF exposure follows moving tissue through a scanner profile. Variable excitation, unknown transmit gain and longitudinal recovery turn past motion into later contrast, even through complete data loss. Opposing through-plane shifts can produce similar instantaneous signals but different subsequent magnetization. Simultaneous slices exchange intensity before the log transform, with echo-specific calibration uncertainty. Each partner has its own anatomical warp and positive Jacobian. Paired intensity and longitudinal bounds are asserted during generation. The scored submission still returns exactly the two functional fields, with an explicit spatial-span tolerance.

The source and line-level crosswalk is in `PROVENANCE.md`. The fixed runner, window block, patch module, license and Dockerfile match the archived bytes. The generator uses the actual redundancy kernel on trailing windows, with a spatial selection threshold per echo and arrival. The decoder consumes restored windows and returns patch grids. The scorer uses float32 regional means and ten-region Pearson connectivity. Timing uses the scanner slice after warping both endpoints. The archived generator blended on reference slices first. That discrepancy was corrected here.
"""
