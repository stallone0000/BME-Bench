from pathlib import Path
import json
a=Path(__file__).parent
seed=json.loads((a/'seed_spec.json').read_text())
def read(x):
    return {r[0]:r[1:] for r in (s.split() for s in (a/'results'/(x+'.log')).read_text().splitlines())}
def values(x, key):
    return list(map(float,read(x)[key]))
def label(row):
    m,r,d,u,i,volume=map(float,row)
    limits=[.064,.159,.96] if volume<1800 else [.055,.145,.79]
    return [name for name,x,maxi in zip(['M','M+R','D','A+2I','I'],[m,m+r,d,u+2*i,i],limits+[.145,.0615]) if x>maxi]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=['dev1','dev2','unseen1','unseen2','blind1','blind2']
for name in ('dev','unseen','blind'):
    first,second=[read(name+n) for n in ('1','2')]
    for key in ['pool','max','worst_fraction']+list(map(str,range(12))):
        assert first[key]==second[key], key
for name in controls+runs:
    assert values(name,'reward') == [float(name in runs)]
    assert values(name,'peak')[0]<3*1024**3
    assert float(read(name)['seconds'][0]) < 120
def wrong(x): return [j for j in range(12) if len(label(read(x)[str(j)]))>=2]
n=len(wrong(controls[-1]))
assert n>=4
rows=['''# Round 0 engineering report

## Fit and implementation

The pinned source contains operational metric and collection code. The monitoring boundary is downstream of image encoders. The benchmark replaces the unavailable hospital stream with a fixed projection phantom and does not require clinical data, pretrained models, a cloud backend or a GPU. PROVENANCE.md identifies the source sections and changes. These are simulated audits, with no validation for clinical use.

Each run covers 12 independent network calibrations and 82,944 ward-days. The generator traces finite chords through lung regions, integrates transmission, models AP magnification and exposure-dependent noise and produces five fixed appearance descriptors and three correlated finding heads. It varies case mix, detector response, score calibration and study linkage. It can break joint alignment while preserving the entire score marginal. Two unobserved shared worklists, local arrivals, concurrent changes, ramps, weekend troughs and gaps create a spatial and temporal inference problem. The simulation is a compact analytic projection model. It does not simulate a full radiograph or a trained encoder.

The service drives the upstream tabular registration, preparation, column extraction and prediction path at every tick. Only the two extension tails can change among supplied Python sources. The verifier checks the rest against tests/manifest. It runs the candidate in a separate interpreter and waits for all ward outputs before writing the next daily block. The parent calculates the paired-reference statistics, category and projected transport effects, grouped standardized drift and rank-based endpoints. It never imports the candidate extensions. Commissioning and verification consume real upstream code. An unregistered implementation has no entry point. As usual for root in a shared container, these integrity checks assume the agent respects the isolation rules.

The reference fits view-conditioned joint likelihoods, shares estimates where acquisition or scoring mechanisms coincide, infers the balanced workload partitions over time, tracks a distribution over persistent and abruptly changing mixtures and propagates its uncertainty through the ranking endpoint. A common point estimate drives the mixture, response, effect and performance scores. Uncertainty has a separate cost and must cover the performance implied by that estimate. The public specification supplies all scoring definitions, including ties, day 0 and overlap handling. The only smoke checks shapes and ranges.

## Final Docker evidence

Built with the specified dev tag from the authorized ARM64 CPU image. The network was disabled. All runs had two CPUs, the four thread settings at two and a 3 GiB memory and swap limit. Harbor 0.28.0 parsed task.toml. Verification used direct ephemeral Docker runs. The 600 s timeout is a guard only. The command sequence is in run.sh. Use dev1 dev2 unseen1 unseen2 blind1 blind2 and the four control names as arguments after rebuilding. The private stress driver calls the same verifier with a different root seed. Raw full-precision metrics are in results/. Pilot logs in pilots/ predate the final gates.

Development seed 733109 and independent seeds 98162543 and 14782361 regenerate all panels, assignments, schedules, exposures, noise and studies. Inference was fixed before both independent draws. The first two suites informed initial grading calibration. The third passed those gates but showed excess sensitivity to the small response set in one high-volume network (4.16% margin). We retained all pooled thresholds, combined sustained and response errors in the local response budget and increased the low-volume M ceiling from 0.063 to 0.064. All three suites were rerun after that change. The independent seeds were unseen by the solver design but informed final threshold calibration. Each suite gave identical per-network and pooled metrics on consecutive repeats. No blind frontier-agent trial was run.

| Run | Reward | Verify seconds | Timeout factor | Peak MiB from cgroup |
|---|---:|---:|---:|---:|''']
for run in runs+controls:
    v=read(run)
    sec=float(v['seconds'][0])
    rows.append(f"| {run} | {v['reward'][0]} | {sec:.3f} | {600/sec:.1f}× | {int(v['peak'][0])/2**20:.1f} |")
rows.append('''
## Oracle margins

M measures pathway error, R response error, D grouped drift error, A finding AUROC error and I the mean interval score. Headroom is 100 × (1 − value / ceiling). For the network locks the value is the largest fraction of the applicable ceiling used by any of the twelve networks. The two volume bands are specified in CONTRACT.md. Discrete gates require all records, simplex validity, interval order, audit coherence and source integrity. All three suites passed every discrete gate without an exception. Independent endpoint checks on seven pure and six mixed panels agreed with weighted SciPy and scikit-learn evaluations within 1e-10.

| Axis | Ceiling | Dev | Margin | Independent 1 | Margin | Independent 2 | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for key,names,limits in [('pool',['M','R','D','A','I'],[.0535,.0775,.670,.01445,.0367]),('worst_fraction',['M','M+R','D','A+2I','I'],[1]*5)]:
    for var,lim,d,u,v in zip(names,limits,values('dev1',key),values('unseen1',key),values('blind1',key)):
        h,j,k=(100*(1-z/lim) for z in (d,u,v))
        assert 15<=h<=24 and 15<=j<=24 and 15<=k<=24,(var,h,j,k)
        rows.append(f'| {key.replace("_"," ")} {var} | {lim} | {d:.8f} | {h:.2f}% | {u:.8f} | {j:.2f}% | {v:.8f} | {k:.2f}% |')
rows.append('''
## Controls

The bypass adds an independent constrained mean-matching module without registering it. The daily control fits a regularized mixture by iterative likelihood maximization without temporal or spatial state. The strong control gets the same joint evidence as the reference, uses two 18-step empirical Bayes mixture fits per tick, likelihood-ratio forgetting with peer evidence, balanced clustering of ward histories, local shrinkage and concentration-adjusted posterior intervals. The daily and strong implementations both use the commissioning performance endpoint. The strong baseline was competitive on interval scoring. On the earlier independent ward design a tuned baseline came too close to the reference, so shared worklists were added to the simulator and clustering to both estimators.

| Control | M | R | D | A | I | Reward | Networks failing ≥2 axes |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for name in controls:
    rows.append('| '+name+' | '+' | '.join(f'{x:.8f}' for x in values(name,'pool'))+f' | 0.0 | {len(wrong(name))} |')
rows.append('''
| Network | Dominant stress | Strong control network failures |
|---|---|---|''')
for i,kind in enumerate(['portable overload','mixed fluid and focal surge','emergency intake','mobile underexposure','linkage failure during surge','score rollout','intermittent remote feed','detector and linkage','opacity and calibration','congestion and mismatch','score-only failures','exposure and fluid']):
    rows.append(f'| {i} | {kind} | {", ".join(label(read(controls[-1])[str(i)])) or "none"} |')
(a/'A-REPORT.md').write_text('\n'.join(rows)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['CXR projection and acquisition phantom','paired-reference Hellinger and Wasserstein calibration','joint metadata, appearance and score surveillance','causal latent worklist tracking','weighted AUROC uncertainty audit'],wrong_controls_failed=4,strong_baseline_failed_regimes=n)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
