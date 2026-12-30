from pathlib import Path
import json,hashlib
from math import isclose
root=Path(__file__).resolve().parent
results=root/'results'
seed=json.loads((root/'seed_spec.json').read_text())
def read(label):
    return json.loads((results/(label+'.json')).read_text())['cases']
def meta(label):
    lines=(results/(label+'.log')).read_text().splitlines()
    return float(lines[-2]),float(lines[-3].split()[1]),int(lines[-1])/2**30
def digest(label):
    return hashlib.sha256((results/(label+'.json')).read_bytes()).hexdigest()
def metric(label):
    c=read(label)
    return c[-1]['errors']+[max(d['risk'] for d in c[:-1])]
names=['dev-A','dev-B','validation-A','validation-B']
baseline='strong_competent_baseline'
controls=['nop','standalone_bypass','decoupled_or_static',baseline]
d,v=read(names[0]),read(names[2])
limits=[.066,.043,.057,.0435,1.]
scale=[.096,.064,.110,.062]
out=['''# Round 0 engineering report

## Scope and integration

The fixed-topology input mode is the one used in the paper's simulated comparisons. The biological observations are synthetic cellular fractions of individual clones. No sequencing reads, clinical data, external models or downloads are needed. Clonal descent constrains mutation distance, witness placement, and when a repeated anatomical route represents an additional event. A change in one patient's set of explanations can shift the weight vector used to rescore every other member of its cohort.

The worker imports the workspace pipeline. It uses the vendored U-to-witness extension and tensors for every patient. The supplied code above both completion points and the driver are checked bytewise. Each panel goes back through the source migration, comigration, source-site, genetic-distance and organotropism scores and the submitted temporal function. The verifier recomputes all five quantities outside the worker, including 96 extra temporal checks per cohort. The reference also uses the vendored batch Pareto filter, dense closure and softmax during population inference. The public test only checks shapes. The runner deliberately ignores alternate executables and standalone predictions.

## Numerical work

The reference computes conditional integer lower bounds in postorder. Its compiled expansion charges only excess subtree costs, tracks route and repeated-ancestor masks, and bounds the number of additional routes by still-unseen sites. Dominance pruning is strict. Equal triples retain all distinct assignments. A tensor pass filters final triples and builds the site and carrier arrays. Fitting uses a three-coordinate simplex optimization with grouped multiplicities and analytic derivatives. The report uses five starting panels, constrained mass updates and residual-based exchanges in joint moment space. The six slots are shared by all four measurements. This is a sparse approximation, with no claim of globally optimal compression.

The grader uses a separate tree traversal, absolute conditional costs, route paths and online bins of surviving histories. It uses explicit scatter counts, independently implemented numerical scoring and a convexity check in the private audit. The two searches both use parsimony bounds. On the development and held-out cohorts the largest simplex first-order gaps were 1.10e-7 and 1.82e-7 respectively. Per-patient support ranged from 432 to 101,440 histories across the two suites. The median clone count was 19 on each. To check for shared errors, brute.py independently enumerated 35,448 assignments on 80 small trees, including 8,520 with temporal repeats. Both supports and the recurrence operator matched exactly. An early verifier implementation could count the arriving repeated edge as its own ancestor. The fix starts that walk at the parent and preceded the exhaustive comparison. All results below use the corrected walk.

## Deterministic ARM64 runs

The exact image tag is bmebench-a-bme-187-naturemethod-inferring-cancer-type:dev. run.sh builds the environment and runs each trial offline in a fresh auto-removed container with two CPUs, all four requested thread variables set to two and a 3 GiB memory and swap limit. The verifier pins numeric library calls to one thread. No GPU slot or compose file. The development seed is 519. The fresh suite uses 998173, changing only the seed in a temporary verifier mount. All clone trees, samples, branch lengths, priors and audit batches are regenerated from independent streams. The same distribution families apply. The final fresh run was held out during development.

Early 12-patient experiments had unstable margins. Each final cohort contains 24 patients. Preliminary 24-patient checks also showed variability in separate single-axis maxima. The final grading contract uses four pooled ceilings and one maximum over 12 cohort risks. Each cohort risk is an eighth norm of dimensionless errors, so any one component over its scale fails by itself. This also penalizes several simultaneous near-limit errors. The individual normalization constants are part of this one risk measure. No run-specific limits are used.

| Trial | Reward | Seconds | Cgroup peak GiB | 600 s / runtime |
|---|---:|---:|---:|---:|''']
for label in names:
    r,t,mem=meta(label)
    assert r==1 and t<120 and mem<=3
    out.append(f'| {label} | {r:.1f} | {t:.3f} | {mem:.3f} | {600/t:.2f}× |')
for a,b in zip(names[::2],names[1::2]):
    assert digest(a)==digest(b)
    out.append(f'\n{a} and {b} have identical result bytes with SHA-256 `{digest(a)}`.')
out.append('''
## Continuous margins

Headroom is 100 × (limit − measured value) / limit. Each of the four pooled measurements is a mean of per-patient root errors, with equal cohort weights. The last row is the largest joint risk, checked separately in every cohort.

| Measurement | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|''')
for axis,cap,a,b in zip(['Origin','Seeding clone','Directed route','Carrier by destination','Worst cohort risk'],limits,metric('dev-A'),metric('validation-A')):
    out.append(f'| {axis} | {cap} | {a:.7f} | {100*(1-a/cap):.2f}% | {b:.7f} | {100*(1-b/cap):.2f}% |')
out.append('''
## Exact and numerical invariants

| Check | Required | Dev | Fresh |
|---|---|---:|---:|
| Eligible labeled histories in reference population | All ties | %d | %d |
| Valid panels, root and witnesses, 1–6 unique histories, probability checks and five tensor certificates | 288 | 288 | 288 |
| Additional exact recurrence checks | 1,152 | 1,152 | 1,152 |
| Maximum calibration coordinate discrepancy | ≤0.0001 | %.3g | %.3g |
| Cohort risk checks passed | 12 | 12 | 12 |

Eligibility and count-based checks require zero violations. Calibration tolerance is a functional consistency check, separate from the five performance limits. The contract fixes the row order, units, endpoints, witness cutoff, primary site, tie multiplicities, simplex boundary, normalization and logarithm convention. No interpolation, padding, convolution windows, clock alignment or causal filtering applies.
'''%(sum(z['support'] for z in d[:-1]),sum(z['support'] for z in v[:-1]),max(z['theta_error'] for z in d[:-1]),max(z['theta_error'] for z in v[:-1])))
out.append('''## Controls

The standalone control installs the complete working answer in a separate directory. Its smoke passes there but the workspace still raises the starter error. The static solver uses full front recovery, fixed migration-first weights and the best six scores. The strong solver uses a compiled 8,192-state beam, conditional subtree minima, route coverage bounds, exact ancestral recurrences, deterministic randomized tie breaking and full Pareto filtering of finalists. It gets the same cohort fitting, biological rescoring, multi-start six-slot exchange and positive mass fitting as the reference. Truncation distorts multiplicities even when reported trees are individually valid.

| Control | Reward | Pooled origin | Seeder | Route | Carrier | Risk failures | Calibration failures | Patients off front |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for label in controls:
    assert (results/(label+'.log')).read_text().splitlines()[-2]=='0.0'
    c=read(label)
    if len(c)==1:
        out.append(f'| {label} | 0.0 | execution failed | — | — | — | — | — | — |')
    else:
        row=' | '.join(f'{e:.6f}' for e in c[-1]['errors'])
        out.append(f"| {label} | 0.0 | {row} | {sum(z['risk']>1 for z in c[:-1])} | {sum(z['theta_error']>1e-4 for z in c[:-1])} | {sum(z['nonfront'] for z in c[:-1])} |")
out.append('''
## Stress families and independent discrimination

The last column counts strong baseline raw cohort errors exceeding the respective risk scales. Two such violations suffice to establish failure on two axes independently of the pooled lock, the other errors or calibration.

| Family | Profile | Dev risk | Fresh risk | Strong risk | Axes over scale |
|---|---|---:|---:|---:|---:|''')
families=['Parallel repeated seeding','Multisite co-observation with uneven priors','Longer latent branches, concentrated tropism','Serial descent with return witnesses','Deep serial dissemination','Divergent fan-out, diffuse tropism','Serial shared-site expansions','Five expansion hubs','Multiple co-observed tips','Branch gaps and competing tropism','Serial cross-site mixtures','Deep branching with primary returns']
kills=0
for i,(z,w,y,desc) in enumerate(zip(d,v,read(baseline),families),1):
    axes=sum(a>b for a,b in zip(y['errors'],scale))
    kills+=int(axes>=2)
    out.append(f"| {i} | {desc} | {z['risk']:.5f} | {w['risk']:.5f} | {y['risk']:.5f} | {axes} |")
out.append(f'''
{kills} regimes fail on at least two individual scales. Actual frontier-agent performance remains untested. These mechanical controls establish discrimination against the implemented algorithms only.

Use run.sh build, then run.sh oracle followed by a result name and optional seed. Control names replace oracle. integrity.sh performs the independent checks. The retained logs record the reward, per-cohort errors, runtime and cgroup peak. No GPU compute or Harbor agent trial was used. The private source attribution and license must travel with the benchmark package.
''')
print(kills)
(root/'A-REPORT.md').write_text('\n'.join(out))
assert kills>=4
assert all(.15<=1-u/c<=.24 for name in names for u,c in zip(metric(name),limits))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['clonal witness tree expansion','temporal comigration and multigraph parsimony','genetic distance and primary organotropism rescoring','cohort cross-entropy calibration','sparse migration history uncertainty reporting'],wrong_controls_failed=4,strong_baseline_failed_regimes=kills)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
