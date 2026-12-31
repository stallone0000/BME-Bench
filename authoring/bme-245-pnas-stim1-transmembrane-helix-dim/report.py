from pathlib import Path
import hashlib, json
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
r=a/'receipts'
def data(k):
    return json.loads((r/(k+'.json')).read_text())
def log(k):
    return (r/(k+'.log')).read_text().splitlines()
def scored(k):
    return [x for x in data(k)['cases'] if 'headroom_pct' in x]
def margins(k):
    return [100*(1-c['value']/c['limit']) for c in scored(k)]
def interval(arr):
    return f'{min(arr):.2f}–{max(arr):.2f}%'
def row(*cols):
    lines.append('| '+' | '.join(map(str,cols))+' |')
lines=[(a/'report-intro.md').read_text()]
add=lines.append
names=['Commitment','Neighbor differences','Equilibrium','Split regret','Reactive coverage']
blind=data('blind_final')
assert blind['counts']['pass']==55 and log('blind_final')[-1]=='1.0'
add('## Regression evidence\n')
add(f"The frozen Role B Docker grader passed all 55 checks in {blind['meta']['total_verify_sec']} s. This was direct Docker execution. The historical Harbor receipts belong to the earlier submissions.\n")
row('Metric','Blind RMS','Original ceiling','Original margin')
row('---','---:','---:','---:')
for name,c in zip(names,scored('blind_final')):
    row(name,c['value'],c['limit'],str(c['headroom_pct'])+'%')
audit=data('audit')
add(f"""
The private barrier test uses eleven equally spaced centers from −0.2 through 0.2 per width, rounded expected local counts at 100 ns, unrestrained isotropic rates and 3,200 sampled unbiased pairs. Neighbor RMS in order of widths 0.15, 0.18, 0.22 and 0.26 was {', '.join(f'{audit[str(w)]:.7f}' for w in (.15,.18,.22,.26))}. All clear the focused regression ceiling 0.00546. The test also checks detailed balance, a dense embedded-chain solution, {audit['lp_checks']} independent restart LPs and finite differences of the harmonic response. Peak sensitivity error was {audit['sensitivity_max_error']:.3g}.

The previous A generator had been replaced. The private legacy.py combines the archived physical workload and the recorded acquisition and seed logic. Replaying the old solver reproduced all 70 historical losses to within 1e−10. The repaired reference also passes all 70 original numerical ceilings, including the low-count settings. This regression uses the previous limits and a separate scoring adapter. It is excluded from the current calibration.
""")
row('Previous A seed','Commitment','Neighbor','Equilibrium','Split','Coverage','Minimum margin')
row('---','---:','---:','---:','---:','---:','---:')
for k,seed in zip(['dev1','fresh1'],['176503981','3482094559']):
    d=json.loads((a/'results-r1'/(k+'.json')).read_text())['metrics']
    vals=data('pilot_regression')[seed]
    margins_old=[]
    for i,group in enumerate([d['pooled'],*d['regimes'].values()]):
        for j,c in enumerate(group.values()):
            assert abs(c['value']-data('replay')[seed][i][j])<1e-10
            margins_old.append(100*(1-vals[i][j]/c['limit']))
    assert min(margins_old)>15
    row(seed,*[f'{x:.7f}' for x in vals[0]],f'{min(margins_old):.2f}%')
fresh=int((r/'fresh.seed').read_text())
add(f"""
## Final Docker campaign

Headroom is 100 × (1 − RMS / ceiling). The development seed is 2026123047. Calibration draw 1089142764 exposed excess off-center slack and was retired to results-r2. A second calibration draw 1112190565 exposed the opposite issue on the same 144 off-center windows, with margins near 13.4% under the interim limits. Its receipts are in results-final. The final scoring groups cover each stress in both individual and combined form, with a separate combined-only gate. The previously published acquisition ceilings remain tighter than or equal to their original values. No calibration draw is counted as unseen. Validation seed {fresh} was drawn after freezing the limits and solver. Only the batch seed changes in a private copy. This tests new realizations of the same families. It does not establish margins for every possible distribution of landscapes.
""")
for f in (task/'tests').iterdir():
    assert f.read_bytes().replace(b'seed=2026123047, per_regime=144, N=21, M=20, n_pairs=3200)\n        meta', f'seed={fresh}, per_regime=144, N=21, M=20, n_pairs=3200)\n        meta'.encode())==(r/'fresh-tests'/f.name).read_bytes()
runs=['dev1','dev2','fresh1','fresh2']
timings=[]
peaks=[]
row('Run','Checks','Reward','Batch s','Verifier s','Child MiB','Cgroup MiB')
row('---','---:','---:','---:','---:','---:','---:')
for k in runs:
    d=data(k)
    assert d['counts']=={'pass':85,'total':85,'fail':0} and log(k)[-1]=='1.0'
    meta=d['meta']
    timings.append(meta['total_verify_sec'])
    peaks.append(int(log(k)[-2])/2**20)
    row(k,'85/85','1.0',meta['batch_sec'],timings[-1],meta['batch_rss_mb'],round(peaks[-1],1))
for k in ('dev','fresh'):
    assert data(k+'1')['meta']['prediction_sha256']==data(k+'2')['meta']['prediction_sha256']
    assert scored(k+'1')==scored(k+'2')
assert max(peaks)<3072 and max(timings)<=120
add(f"""
Within each seed both runs produced byte-identical prediction arrays and identical metric records. The verifier has {600/max(timings):.2f}× time headroom. Every run passed 5 integrity checks, 10 interface checks, and 5 batch checks covering time, memory, shape, validity and restart stock. No invalid windows or excess allocations occurred. Hashes and detailed check outcomes are in receipts.
""")
row('Axis','Dev RMS','Dev margin','Dev group range','Fresh RMS','Fresh margin','Fresh group range')
row('---','---:','---:','---:','---:','---:','---:')
binding=[]
for i,name in enumerate(names):
    cols=[]
    for k in ('dev1','fresh1'):
        m=margins(k)[i::5]
        binding.extend([m[0],min(m[1:])])
        cols.extend([f"{scored(k)[i]['value']:.7f}", f'{m[0]:.2f}%', interval(m[1:])])
    row(name,*cols)
add('\nAll group margins below are percentages in development / validation order. Each column is a separate loss.\n')
row('Group',*names)
row('---','---:','---:','---:','---:','---:')
for i in range(5,65,5):
    row(scored('dev1')[i]['family'],*[f"{margins('dev1')[j]:.2f} / {margins('fresh1')[j]:.2f}" for j in range(i,i+5)])
add(f"""
Pooled and tightest group margins span {interval(binding)}. Across all individual comparisons the interval is {interval(margins('dev1')+margins('fresh1'))}. Each group ceiling is a hard gate. One nonbinding check on the validation draw exceeds the 24% target by 0.30 percentage points (positive-intercept tilt and curvature, commitment). The other 129 comparisons are within the 15–24% band. The limits were kept fixed after validation.

## Control discrimination

The matched quasi-Poisson baseline shares the spatial basis, release solve, archive inference and constrained planner. It absorbs mean loss into the mobility and inflates variance for incomplete capture. The decoupled control uses an independent smooth logit fit for the archive and the count fit for equilibrium. The standalone alternative installs the full computation in a separate tree and passes smoke there. The staged hooks remain the starter. The override control installs the complete fit but directly computes probabilities in a replacement method.
""")
controls=['nop','standalone_bypass','override','decoupled_or_static','strong_competent_baseline']
row('Control','Reward','Checks passed','Seconds','Failing groups','Pooled failures or rejection')
row('---','---:','---:','---:','---:','---')
for k in controls:
    d=data(k)
    assert log(k)[-1]=='0.0' and d['counts']['fail']
    counts=d['counts']
    meta=d['meta']
    times=meta.get('total_verify_sec',meta.get('elapsed_sec'))
    groups=[sum(not c['passed'] for c in scored(k)[j:j+5]) for j in range(5,len(scored(k)),5)]
    failures=', '.join(f"{c['name'][7:]} {c['value']:.6f}" for c in scored(k)[:5] if not c['passed'])
    if k=='override':
        assert any(c['name']=='no_base_method_overrides' and not c['passed'] for c in d['cases'])
        failures='Inherited conversion replaced'
    elif k in controls[:2]:
        failures+=' and restart stock'
    row(k,'0.0',f"{counts['pass']}/{counts['total']}",times,sum(bool(x) for x in groups) if groups else 'probe',failures)
    if k=='strong_competent_baseline':
        strong=sum(v>=2 for v in groups)
        assert strong>=4 and all(c['passed'] for c in d['cases'][:20])
        strong_rows=[scored(k)[j:j+5] for j in range(0,65,5)]
add('\nThe strong control fails at least two axes in '+str(strong)+' of 12 groups. The table gives its raw losses. Bold cells exceed a ceiling.\n')
row('Group',*names)
row('---','---:','---:','---:','---:','---:')
for cells in strong_rows:
    row(cells[0]['family'],*[(f"{c['value']:.6f}" if c['passed'] else f"**{c['value']:.6f}**") for c in cells])
add("""
## Reproduction and handoff

Run verify.sh in this directory to build the authorized dev image, run the regression checks, execute the current suite and seed-only validation twice each, run all five controls and regenerate this report. Its exit trap removes the dev tag. The active raw receipts are under receipts. Development and validation labels are fixed in the verifier and receipts/fresh.seed. The pre-repair reports are historical. Role B should independently verify the updated public limits and compare the new hashes in PUBLIC-HANDOFF.md. The active task tree contains only plain text, with no source identifiers or machine paths and only the standard license URLs.
""")
(a/'A-REPORT.md').write_text('\n'.join(lines))
seed=json.loads((a/'seed_spec.json').read_text())
status={k:seed[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],
    real_system_mechanisms=['Helix contact geometry and latent restrained reversible kinetics',
      'Released first-passage inference from biased shooting pairs and partial jump logs',
      'Stock-constrained restart allocation for split yield and reactive coverage'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong,
    verification='receipts',blind_docker_passed=55,oracle_rewards=[1.0]*4,checks_per_run=85,
    oracle_max_seconds=max(timings),peak_cgroup_mib=round(max(peaks),2),runtime_headroom=round(600/max(timings),2),
    validation_seed=fresh,validation_pooled_headroom_pct=[round(x,3) for x in margins('fresh1')[:5]],
    binding_margin_pct=[round(min(binding),3),round(max(binding),3)],
    all_margin_pct=[round(op(margins('fresh1')+margins('dev1')),3) for op in (min,max)])
print(json.dumps(status,indent=2))
assert 15<=min(binding) and max(binding)<=24
all_checks=margins('fresh1')+margins('dev1')
assert max(all_checks)<=28 and min(all_checks)>=15
assert all(18<=x<=24 for k in ('dev1','fresh1') for x in margins(k)[:5])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
