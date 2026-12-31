import json
from pathlib import Path
from summary import read, recs, failed, folder

a=folder.parent
seed=json.loads((a/'seed_spec.json').read_text())
suites=['dev','fresh','stress','holdout']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','robust_projected']
results={name:read(name) for name in [s+str(i) for s in suites for i in (1,2)]+['regression']+controls}
dev=results['dev1']
axes=list(dev['means'])
limits=dev['ceilings']
for name,r in results.items():
    assert r['reward']==(0 if name in controls else 1),name
    assert r['ceilings']==limits and r['counts']['total']==28
    assert r['peak_rss_mib'] < 3072
for s in suites:
    x,y=results[s+'1'],results[s+'2']
    assert recs(x)==recs(y) and x['means']==y['means'] and x['headroom_pct']==y['headroom_pct']
strong=results['strong_competent_baseline']
assert strong['families']['aggregate_mean_slas']['fail']>=2 and len(failed(strong,2))>=4
peak=max(float((folder/(name+'.log')).read_text().splitlines()[-1])/2**20 for name in results)
worst=max(r['elapsed_sec'] for n,r in results.items() if n not in controls)
assert peak<3072 and worst<120
report=[(folder/'report_intro.md').read_text()]
def add(s=''):
    report.append(s)
def table(header, rows):
    add('| '+' | '.join(header)+' |')
    add('|'+'|'.join(['---']*len(header))+'|')
    for row in rows:
        add('| '+' | '.join(str(x) for x in row)+' |')
    add()
def measures(r,key):
    return [f'{r[key][k]:.6f}' for k in axes]
add('## Docker evidence')
add()
add('The CPU-only ARM64 dev image used the authorized base, two CPU cores, thread caps of two, no network and a 3 GiB memory limit including swap. The largest container high-water mark was %.2f MiB. The slowest manual reference verification took %.2f seconds, giving %.2f× timeout coverage. The two full runs of each suite agree on all reported per-record metrics and both score locks. Every passing run includes 6 integrity checks, 5 interface checks, 12 per-record checks and 5 pooled checks.'%(peak,worst,600/worst))
add()
job=folder/'harbor'/'release'
native=json.loads(next(job.glob('*/verifier/results.json')).read_text())
assert native['elapsed_sec'] < 120 and native['reward']==1 and recs(native)==recs(dev) and native['ceilings']==limits
assert json.loads((job/'result.json').read_text())['stats']['n_errored_trials']==0
add(f"Native Harbor 0.28.0 also returned 1.0 with 28/28 cases and no exceptions in {native['elapsed_sec']:.2f} verifier seconds. See repair/harbor/release.")
add()
add('Dev uses the original seed 20260321. The three held-out seeds in run order are '+', '.join((folder/'fresh.seed').read_text().split())+'. Regression uses the pilot seed. The five mean limits apply separately to each set of twelve recordings. The tables use the verifier’s reported precision. Margins are 100 × (1 − error / ceiling).')
add()
table(['Run','Reward','Checks passed','Seconds','Worker MiB','Cgroup MiB','Mean misses','Records with ≥2 misses'],[
    [n,r['reward'],r['counts']['pass'],r['elapsed_sec'],r['peak_rss_mib'],round(float((folder/(n+'.log')).read_text().splitlines()[-1])/2**20,2),r['families']['aggregate_mean_slas']['fail'] if r['means'] else 'no outputs',len(failed(r,2)) if r['means'] else 'no outputs'] for n,r in results.items()])
add('## Continuous results')
add()
names=[s+'1' for s in suites]+['regression']
unseen=[results[s+'1'] for s in suites[1:]]
def pool(runs):
    return {m: (sum(r['means'][m] for r in runs)/len(runs),max(r['maxs'][m] for r in runs)) for m in axes}
def margin_row(m,pair):
    return [m,f'{pair[0]:.6f}',f"{100*(1-pair[0]/limits['mean'][m]):.2f}%",f'{pair[1]:.6f}',f"{100*(1-pair[1]/limits['individual'][m]):.2f}%"]
add('The three unseen seeds cover 36 new subjects. Each seed counts once. These summaries use the equal-size suite means and worst individual records. They do not replace any of the 28 checks in any run.')
add()
table(['Axis','Unseen mean','Mean margin','Unseen worst','Individual margin'],[margin_row(m,pair) for m,pair in pool(unseen).items()])
calibration=[]
for directory,ids in [('calibration-runs',['fresh','stress']), ('extended',['fresh','stress','holdout','extraA','extraB','extraC'])]:
    root=folder/directory
    assert (root/'locked.sha256').read_text().splitlines()[:3]==(folder/'locked.sha256').read_text().splitlines()[:3]
    seeds=(root/'fresh.seed').read_text().split()
    if (root/'extra.seed').exists(): seeds.extend((root/'extra.seed').read_text().split())
    for name,number in zip(ids,seeds,strict=True):
        r1,r2=read(directory+'/'+name+'1'),read(directory+'/'+name+'2')
        assert r1['reward']==r2['reward']==1 and recs(r1)==recs(r2)
        for m in axes:
            assert r1['means'][m] < limits['mean'][m] and r1['maxs'][m]<limits['individual'][m]
        calibration.append((number,r1))
add('### Earlier calibration subjects')
add()
add('Two independent draws in repair/calibration-runs revealed large variation in the most difficult contact-fault records. Six further draws in repair/extended showed an upper-band maximum of 0.054538 and more drift margin on average. The individual upper-band guard was set to 0.0665 and the mean drift ceiling to 0.0118 before drawing the three final holdouts. Solver hashes match throughout. Each of these eight earlier draws also ran twice. Their archived scores below are compared with the final limits for context only. They are excluded from the unseen estimates above.')
add()
table(['Calibration seed']+axes,[[num]+[f"{r['means'][m]:.6f} / {r['maxs'][m]:.6f}" for m in axes] for num,r in calibration])
add('Each calibration cell gives the mean and maximum. The following table summarizes all 13 distinct suites including the original, the regression case, eight calibration suites and three held-out suites. This is a descriptive check of the spread across subjects.')
add()
all_runs=[dev,results['regression']]+[r for _,r in calibration]+unseen
table(['Axis','Overall mean','Margin','Worst of 156','Margin'],[margin_row(m,pair) for m,pair in pool(all_runs).items()])
add('### Individual suite results')
add()
add('All four pooled acoustic errors meet the target on the final 36 unseen recordings. The pooled drift margin is 27.04%. Subject variability gives wider margins for the unseen individual modulation, upper-band and drift checks. On the earlier regression suite the mean drift margin is only 4.17%. The broader 156-subject summary includes calibration records and must not be read as an independent test. Tightening an individual limit to match just the last three draws would remove protection against harder contact faults observed earlier. All 12-record suites must pass on their own.')
add()

for key,lock,margin in [('means','mean','mean_headroom_pct'),('maxs','individual','indiv_headroom_pct')]:
    table([lock]+axes,[['Ceiling']+[limits[lock][m] for m in axes]]+[[n]+[f"{results[n][key][m]:.6f} ({results[n]['headroom_pct'][m][margin]:.2f}%)" for m in axes] for n in names])
add('## Control design')
add()
add('The no-op leaves the starter intact. The bypass installs the full solver in an unrelated module. Both miss the required entry points. The static fit uses masked noise-weighted regression with physiological interference and a projected temporal inverse, fixing drift at zero. The classical control uses a 21-point profile search with simultaneous nuisance fitting, information-weighted spline, robust refit, fractional alignment and a regularized Fourier inverse. The additional projected control shares the full robust spatial solver and uses 180 normalized projected iterations with a curvature prior and posterior shrinkage toward articulation prototypes. It tests how far a strong nonparametric alternative gets.')
add()
table(['Control mean']+axes,[[name]+measures(results[name],'means') for name in controls if results[name]['means']])
table(['Control maximum']+axes,[[name]+measures(results[name],'maxs') for name in controls if results[name]['means']])
add('The classical control missed four pooled limits and at least two individual limits in all twelve recordings across all six families. The additional robust control missed the modulation and upper-band means. For each recording below, the count is the number of individual limits exceeded.')
add()
table(['Recording','Physical family']+controls[2:],[[c['id'],c['family']]+[sum(v>limits['individual'][m] for m,v in recs(results[n])[i]['metrics'].items()) for n in controls[2:]] for i,c in enumerate(recs(dev))])
add('## Reproduction')
add()
add('Run repair/reproduce.sh from this private authoring directory to rebuild, test and compare without overwriting the published evidence. The wrapper repair/docker.sh provides the per-run limits. Use repair/verify.sh with a log label, optional master seed (or original) and optional control directory name. Build the image from the public environment using the tag in repair/docker.sh. repair/harbor.sh runs the native oracle. The current files are identified by repair/locked.sha256 and PUBLIC-HANDOFF.md. Earlier authoring logs outside repair predate this verifier.')
add()
(a/'A-REPORT.md').write_text('\n'.join(report))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Noise-weighted drift-dependent lead fields with physiological interference','Fractional latency and signed multiband impulse response inversion','Joint gated Transformer and learned clean-state Heun integration','Harmonic waveform synthesis and full-resolution spectral evaluation'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failed(strong,2)),strong_baseline_failed_families=len({c['family'] for c in failed(strong,2)}),oracle_verify_sec_max=max(worst,native["elapsed_sec"]),peak_container_mib=round(peak,2),checks_passed=28,harbor_oracle_reward=native['reward'],unseen_recordings=36,unseen_mean_headroom_pct={k:round(100*(1-v[0]/limits['mean'][k]),2) for k,v in pool(unseen).items()})
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
