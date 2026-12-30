import json,datetime
from pathlib import Path
b=Path(__file__).resolve().parent
a=b.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p): return json.loads(p.read_text())
def receipt(p):
    r=read(p/'results.json')
    r['reward']=float((p/'reward.txt').read_text())
    r['values']={(x['family'],x['name']):x for x in r['cases'] if 'limit' in x}
    return r
controls=['nop','standalone-bypass','static','strong','round1']
data={k:receipt(b/(k+'-logs')/'verifier') for k in controls}
for agent in ['oracle','nop']:
    folder=jobs/(a.name+'-'+agent)
    trial=next(folder.glob('*/result.json'))
    stats=read(folder/'result.json')['stats']
    tr=read(trial)
    assert tr['exception_info'] is None and stats['n_errored_trials']==0 and stats['n_completed_trials']==1
    r=receipt(trial.parent/'verifier')
    assert r['reward']==tr['verifier_result']['rewards']['reward']
    end,start=[datetime.datetime.fromisoformat(tr['verifier'][key].replace('Z','+00:00')) for key in ['finished_at','started_at']]
    r['time']=(end-start).total_seconds()
    data['Harbor '+agent]=r
oracle=data['Harbor oracle']
print('# Round 2 independent verification')
print("""
The independent suite uses 216 synthetic chromosomes per cohort and seed components (391720, cohort index, chromosome index). Each cohort cycles through eight regimes 27 times. They cover chromosome and probability boundaries, dense conversion windows, flanking contrasts, long phase bridges, reversal bursts, allele collisions with shared clones, dropout with stutter, and offspring recurrence. Boundary cases include missing assays, tied alleles, deterministic switches, depth exclusion, 2 to 144 rows and 2 to 5 siblings. The CPU contract applies even though the base image includes GPU support. All nine handoff digests matched. Public files contained no identified provenance leaks. The image inherits root. After the blind freeze I located the upstream operators in the tandem-repeat consistency and inheritance-vector Viterbi modules. The supplied repeat operator is a vectorized adaptation.

The public driver and preserved prefixes are checked by SHA-256. A fresh unprivileged, single-threaded worker runs the submitted modules from a temporary directory. Local Python monitoring checks operator entry and code identity. Only fixed-size float64 predictions cross back to the grader. Reference labels stay in the parent. The grader independently checks the probability constraints and aggregates the six raw numerators with interval or valid-pair denominators. Only nominated intervals receive weight eight. Input corruption has no specified response, so the verifier tests malformed submissions and invalid predictions without inventing malformed chromosome semantics. Monitoring provides execution evidence and does not prove semantic use of every argument.

The first blind sizing pilot included frequent large sibships. I stopped the pilot oracle after 152 seconds with only 5,038,256 prediction bytes written, already outside the 150-second target. That interrupted run and partial diagnostics do not count as acceptance evidence. The final generator changes only sibling counts. It keeps 26 two-child, 175 three-child, 14 four-child and one five-child panel per cohort. All final controls and both native runs use the revised freeze in b-controls/frozen.sha256. The pilot is preserved under b-controls/pilot. No threshold was changed.

## Execution and controls

Each run has 864 panel checks, 30 numerical gates, one staging check and one worker check. Unreached checks count as failures. Manual seconds include generation and worker execution through exit. Native times use Harbor verifier timestamps. Both native jobs used Harbor 0.28.0 with the Docker backend and zero trial exceptions.

| Run | Passed | Failed | Reward | Seconds | Worker peak KiB |
|---|---:|---:|---:|---:|---:|""")
for name,r in data.items():
    print('|',name,'|',r['counts']['pass'],'|',r['counts']['fail'],'|',r['reward'],'|',r.get('time',r.get('elapsed','—')),'|',r.get('peak_kib','—'),'|')
print(f"""
The outer timeout is 600 seconds, or {600/oracle['time']:.3f} times native oracle verification time. The worker deadline is 580 seconds and the peak RSS ceiling is 524288 KiB.

The starter raises NotImplementedError. The standalone marker estimator replaces the driver and fails staging. Static reports half membership, no changes and no mutations. Strong uses sibling subset forward-backward smoothing with bridge memory, shared reversal, noisy comparisons, marginal tract boundary hazards and smoothed offspring linkage. It integrates diploid assignment, assay bias, dropout, mosaic priors, spanning support and recurrent offspring length evidence, approximating shared repeat variables separately for each child. The archived Round 1 modules match both SHA-256 values in r2/controls.sha256.

## Losses

Room is 100 times one minus oracle loss divided by the ceiling. Raw unrounded values determine acceptance.

| Scope | Metric | Oracle | Strong | Round 1 | Ceiling | Room |
|---|---|---:|---:|---:|---:|---:|""")
margins=[]
for key,v in oracle['values'].items():
    room=100*(1-v['value']/v['limit'])
    margins.append(room)
    print('',*key, v['value'],data['strong']['values'][key]['value'],data['round1']['values'][key]['value'],v['limit'],f'{room:.4f}%','',sep=' | ')
print(f'\nMinimum loss headroom is {min(margins):.4f}%.')
print("""
## Decision and counterexample

**Needs A repair.** The archived winner receives 1.0 on all 896 checks. It models sibling configurations, phase bridges and repeat assignments but does not read focus, contrast, mosaic, trace or recur. Both the large pilot and the final sizing give that result. The four other controls all receive 0.0. The independent strong baseline fails inheritance and change across all five scopes.

The public conditional observation law leaves the cohort covariates unspecified. Here the marker errors range from 0.007 to 0.058, the independent risk is 0.055 to 0.18, and the orthogonal assay is available with probability 0.39 or 0.60. These legitimate settings allow the old strategy to pass. This finding applies to this independent distribution. It does not invalidate results on other distributions. The public and handoff documents should specify cohort stress ranges or a reproducible covariate sampling recipe without revealing hidden seeds. In particular specify marker outages around tract edges, clone and dropout frequencies and the mix of sibship sizes. Recheck fresh draws and the prior winner before fixing loss ceilings.

The following single-suite intervals would preserve 15% oracle room while rejecting the old strategy. Lower endpoints are inclusive and upper endpoints exclusive. Validate any new ceiling on independent draws.

| Scope | Axis | Oracle divided by 0.85 | Archived winner |
|---|---|---:|---:|""")
for key,x in oracle['values'].items():
    if key[1] in ('Inheritance','Change'):
        y=data['round1']['values'][key]['value']
        if y>x['value']/.85: print('',*key,x['value']/.85,y,'',sep=' | ')
print("""
## Reproduction

Run from the repository root on the specified ARM64 host. The native script replaces only the two task-specific verification job directories. The check script confirmed zero losses for perfect predictions across all 864 panels, rejection of six malformed prediction variants, class tie order and the double penalty for a wrong signed event. The binary prediction stream totals 22,442,176 bytes.

```bash
id=bme-130-nature-human-de-novo-mutation-rate
b=authoring/$id/b-controls
sha256sum -c "$b/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for control in round1 strong static standalone-bypass nop
do
    bash "$b/run.sh" "$control"
done
docker run --rm --network none -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$b/check.py:/check.py:ro" -e PYTHONPATH=/tests bmebench-b-$id:verify python3 /check.py
docker rmi -f bmebench-b-$id:verify
source /data/shared/envs/harbor-bench/bin/activate
bash "$b/native.sh"
python3 "$b/report.py"
```
""")
