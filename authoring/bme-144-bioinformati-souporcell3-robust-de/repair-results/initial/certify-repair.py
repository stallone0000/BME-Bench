"""Check the frozen task, independent generator, controls and final receipts."""
import ast
import json
import subprocess
from pathlib import Path
from statistics import mean

a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
out = a/'repair-results'
seed = json.loads((a/'seed_spec.json').read_text())
for manifest in ('frozen.sha256','public.sha256'):
    subprocess.run(['sha256sum','--quiet','-c',str(out/manifest)],cwd=t,check=True)
for path in ('bridge.py','engine.rs'):
    assert (t/'environment'/path).read_bytes() == (t/'tests'/('trusted_'+path)).read_bytes()
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=a/'upstream-repo',text=True).strip() == seed['head_sha']
src=(a/'upstream-repo/souporcell/src/main.rs').read_text().splitlines()
def trim(lines):
    return ''.join(l.split('//')[0].strip() for l in lines)
lines=[(360,397),(409,432),(443,466),(476,484),(683,705)]
extract=trim(sum((src[i-1:j] for i,j in lines),[]))
assert trim((t/'environment/engine.rs').read_text().split('use std::io')[0].splitlines())==extract
suite=(t/'tests/hidden_suite.py').read_text()
old=(out/'pilot/hidden_suite.py').read_text()
def parse(s):
    first,rest=s.split('CAPS = ')
    caps,last=rest.split('\n\n',1)
    return first+last,ast.literal_eval(caps)
source,caps=parse(suite)
orig,previous=parse(old)
assert source==orig
axes=tuple(caps['Pooled'])
assert all(caps[g][x]<=previous[g][x] for g in caps for x in axes)
groups=list(caps)[:-1]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','r0_winner']
oracles=['dev','dev-repeat','holdout','holdout-repeat','holdout-b','holdout-c']
runs={}
def scores(r):
    return {key:{k:v for k,v in info.items() if not k.endswith('_sec')}
            for key,info in r['metrics']['experiments'].items()}
def check(directory,oracle):
    doc=json.loads((directory/'results.json').read_text())
    assert len(scores(doc))==18 and all(len(x['lanes'])==4 for x in scores(doc).values())
    assert doc['counts']['total']==86
    assert float((directory/'reward.txt').read_text())==doc['reward']==float(oracle)
    assert all(doc['families'][key]['fail']==0 for key in ('integrity','probes','resources'))
    assert all(c['pass'] for c in doc['cases'] if c['id'].endswith('_execution'))
    if oracle:
        assert doc['counts']['pass']==86
    return doc
def values(doc):
    return dict(doc['metrics']['regimes'],Pooled=doc['metrics']['pooled'])
def failures(doc):
    return {g:[x for x in axes if v[x]>caps[g][x]] for g,v in values(doc).items()}
def margins(doc):
    return {g:{x:100*(1-v[x]/caps[g][x]) for x in axes} for g,v in values(doc).items()}
for name in oracles+controls:
    directory=out/name
    subprocess.run(['sha256sum','--quiet','-c',str(directory/'digests')],check=True)
    if name.startswith('holdout'):
        use_seed={'holdout-b':248136579,'holdout-c':640285713}.get(name,731905241)
        assert (directory/'hidden_suite.py').read_text()==suite.replace('BASE_SEED = 918273645',f'BASE_SEED = {use_seed}')
    runs[name]=check(directory,name in oracles)
for name in ['dev','holdout']:
    assert scores(runs[name])==scores(runs[name+'-repeat'])
assert scores(runs['dev'])==scores(check(out/'calibration/dev',True))
assert scores(runs['standalone_bypass'])==scores(runs['nop'])
assert scores(runs['holdout'])!=scores(runs['dev'])
strong=failures(runs['strong_competent_baseline'])
multi=sum(len(strong[g])>=2 for g in groups)
assert multi>=4
for n in controls:
    assert all(failures(runs[n])[g] for g in groups)
trialdir,=(out/'harbor/repair-oracle').glob('*/verifier')
trial=json.loads((trialdir.parent/'result.json').read_text())
assert trial['exception_info'] is None and trial['verifier_result']['rewards']['reward']==1
runs['Harbor']=check(trialdir,True)
assert scores(runs['Harbor'])==scores(runs['dev'])
worst=max(r['resources']['elapsed_sec'] for r in runs.values() if r['reward'])
peak=max(r['resources']['combined_peak_rss_mib'] for r in runs.values() if r['reward'])
assert worst<=150 and peak<=3072
report=[(a/'repair-report.md').read_text().rstrip(),'']
add=report.append
add('## Final receipts\n')
add('| Run | Reward | Checks | Failed groups of 6 | Seconds | Peak MiB | Dosage | Singlet | Escape | Doublet | Pair |')
add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for name,r in runs.items():
    F=failures(r)
    res=r['resources']
    pool=' | '.join(f'{r["metrics"]["pooled"][x]:.6f}' for x in axes)
    add(f'| {name} | {r["reward"]} | {r["counts"]["pass"]}/86 | {sum(bool(F[g]) for g in groups)} | {res["elapsed_sec"]:.3f} | {res["combined_peak_rss_mib"]:.2f} | {pool} |')
add('')
add(f'Native Harbor 0.28.0 trial {trialdir.parent.name} finished with no exception. The slowest oracle took {worst:.3f} s, leaving {600/worst:.2f}× against the 600 s budget. Peak oracle RSS was {peak:.2f} MiB. There are no GPU allocations. Every control completed 18 experiments and passed the integrity, probe and resource checks.\n')
add('### Strong baseline errors on the two failed axes\n')
add('| Group | Escape | Ceiling | Doublet | Ceiling |')
add('|---|---:|---:|---:|---:|')
for g,v in values(runs['strong_competent_baseline']).items():
    add(f'| {g} | {v["escape"]:.6f} | {caps[g]["escape"]:.3f} | {v["doublet"]:.6f} | {caps[g]["doublet"]:.2f} |')
add('')
ranges={}
for n,label in [('dev','Official seed 918273645'),('holdout','Holdout seed 731905241')]:
    r=runs[n]
    h=margins(r)
    vals=[z for row in h.values() for z in row.values()]
    ranges[n]=[min(vals),max(vals)]
    print(n,ranges[n])
    assert min(vals)>=15 and max(vals)<=28
    add(f'### {label}\n')
    add('| Group | Dosage | Singlet | Escape | Doublet | Pair |')
    add('|---|---:|---:|---:|---:|---:|')
    for g,v in values(r).items():
        add('| '+g+' | '+' | '.join(f'{v[x]:.6f} ({h[g][x]:.2f}%)' for x in axes)+' |')
    add('')
    recall,ari=[min(c[key] for c in scores(r).values()) for key in ('min_recall','ari')]
    add(f'Minimum recall was {recall:.6f} against 0.80 ({100*(1-.8/recall):.2f}%). Minimum ARI was {ari:.6f} against 0.83 ({100*(1-.83/ari):.2f}%). All discovery and lane metrics matched exactly on repeat.\n')
add('### Singlet RMS by lane on the official suite\n')
add('| Group | Lane 1 | Lane 2 | Lane 3 | Lane 4 |')
add('|---|---:|---:|---:|---:|')
for g in groups:
    rows=[r['lanes'] for r in scores(runs['dev']).values() if r['regime']==g]
    add('| '+g+' | '+' | '.join(f'{mean(v[j]["singlet"] for v in rows):.6f}' for j in range(4))+' |')
add('')
add('### Independent stress checks\n')
add('Two additional independent seeds test variation across cohorts. The summary below includes all three holdouts. Averages across seeds are diagnostic only. Each run still has its own 86 grading checks and receives its own reward.\n')
holdouts=['holdout','holdout-b','holdout-c']
seeds=[731905241,248136579,640285713]
add('| Seed | Checks | Lowest margin | Highest margin | Pooled minimum | Pooled maximum |')
add('|---|---:|---:|---:|---:|---:|')
for label,s in zip(holdouts,seeds):
    h=margins(runs[label])
    x=[v for row in h.values() for v in row.values()]
    pool=h['Pooled'].values()
    ranges[label]=[min(x),max(x)]
    print(label, ranges[label])
    add(f'| {s} | {runs[label]["counts"]["pass"]}/86 | {min(x):.3f}% | {max(x):.3f}% | {min(pool):.3f}% | {max(pool):.3f}% |')
add('')
avg=[mean(margins(runs[n])[g][x] for n in holdouts) for g in caps for x in axes]
add(f'Across the three independent cohorts, the 35 mean margins range from {min(avg):.3f}% to {max(avg):.3f}%.\n')
all_values=[v for pair in ranges.values() for v in pair]
status=json.loads((out/'A-STATUS.json').read_text())
status.update(status='ready_for_b',task_id=a.name,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
              subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
              wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(bool(strong[g]) for g in groups),
              strong_baseline_multi_axis_regimes=multi,reward={k:v['reward'] for k,v in runs.items()},
              oracle_min_runtime_headroom=round(600/worst,3),oracle_max_verify_sec=worst,oracle_peak_mib=peak,
              continuous_error_headroom_pct=[round(min(all_values),3),round(max(all_values),3)],
              headroom_by_suite_pct={n:[round(y,3) for y in x] for n,x in ranges.items()},
              dev_and_validation_repeats_exact=True,oracle_checks_passed=86,oracle_checks_total=86,
              harbor_oracle_reward=1.0,harbor_trial=trialdir.parent.name,
              manifest='repair-results/frozen.sha256',repair='ORACLE_LANE1_HET_ANCHOR_BUG',
              holdout_seeds=seeds,holdout_mean_margin_range_pct=[round(min(avg),3),round(max(avg),3)])
status['real_system_mechanisms'][-1]='Source-aware diploid inference and state-marginalized asymmetric doublet scoring'
(a/'A-REPORT.md').write_text('\n'.join(report)+'\n')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print('All receipts consistent',status['continuous_error_headroom_pct'])
