from summarize import *
import json
from math import ceil
axes=['RNA response','ATAC response','RNA sensitivity','ATAC sensitivity','Assay']
tests=['oracle1','oracle2','fresh1','fresh2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','joint_refit']
def read(k):
    return (a/'results'/k).read_text()
def scores(k):
    txt=read(k)
    return txt[txt.index('regimes'):txt.index('failures')]
def sec(s):
    m,v=s.split('m')
    return int(m)*60+float(v[:-1])
def make():
    print('''# Round 0 engineering report

## Scope and grounding

This CPU benchmark compresses an actual paired RNA and chromatin attention operator. Each profile has 24 latent features on each side and 5 noise levels. A 192-pair cache replaces 576 possible directed counterparts in each direction, with one common support, two sets of normalized positive weights, and a minimum of four incident pairs. All five levels must share that support and calibration. A pair spent on a rare peak cannot be spent elsewhere. Matching a mean can destroy the derivative or distort the decoded probability profile.

The private PROVENANCE.md gives line and section references. The mandatory execution path is GaussianDiffusion.q_sample → normalized paired inputs → Profile.plan → Cell.sparse → independent CrossAttentionBlock_cell._forward and masked replay → autograd and Decoder.decode. A hash check protects the frozen operators and requires both extension files to change. Isolated worker processes run the extensions on the same projection tensors as the verifier. The scoring process retains separate tensors and heads, accepts fixed-length binary arrays, verifies all four sparse outputs, and derives scores from its own replay. This protects numerical checks from ordinary implementation errors. As in other in-container tasks, it assumes a cooperative solver respecting the verification boundary.

The source release supports single-cell training and full reverse sampling. This task targets its inference kernel with controlled projections, upstream corruption, assay likelihoods and real derivatives. It does not train an atlas, infer a clinical effect, reproduce published cohort scores, or benchmark GPU throughput. No GPU slot, service, private sample or external checkpoint is needed.

## Phantoms and design checks

Each of twelve regimes contains 48 independent paired profiles from shared lineage and maturation factors, assay-specific loadings, gamma-Poisson counts, binary accessibility and tied diagnostic projections. The schedule couples noise levels through one Gaussian draw per modality. The dimensions, clocks, weights and seed boundaries are explicit in tests/cases.py. Regime order in each raw log follows this table.

| ID | Mean depth parameter | Dispersion | Baseline opening | Program scale | Mixture | Signed gains | Noise indices |
|---|---:|---:|---:|---:|---:|---|---|''')
    import ast
    conditions=ast.literal_eval((t/'tests/cases.py').read_text().split('conditions = ')[1].split('def suite')[0].strip())
    for i,(*pars,c,d,clock) in enumerate(conditions):
        print('|',i+1,'|',' | '.join(map(str,pars)),'|',c,d,'|',', '.join(map(str,clock)),'|')
    print('''
In the first pilot, an unweighted cache let multistart local search approach annealing within roughly 4% on pooled scores. The final task requires direction-specific calibration on a shared graph. The reference converts projected messages and their self derivatives to first and centered second moments. Clearing the normalizer gives coupled nonnegative least-squares residuals. At each deletion it measures the loss of refitting without the candidate, updates both affected endpoints, and retains minimum incidence. A final normalized fit and sparse grouped evaluation implement the service. This trades moment precision against support available to the other direction. No cohort identifiers or tuning to individual examples enter the solution.

The 24-cell pilot had unstable worst-regime margins. Doubling cohort size and checking calibration runs with seeds 43172 and 912401 preceded the independent check. All comparisons use raw scores. Headroom is 100 × (ceiling − error) / ceiling. Worst is the maximum cohort mean per axis, so a single cohort over any ceiling fails.

| Lock | Axis | Ceiling | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|''')
    dev=take('oracle1')[0]
    fresh=take('fresh1')[0]
    for j,(x,y,z) in enumerate(zip(dev,fresh,limits())):
        p,q=[100*(1-r/z) for r in (x,y)]
        print(f'| {"Pooled" if j<5 else "Worst"} | {axes[j%5]} | {z:.6f} | {x:.9f} | {p:.2f}% | {y:.9f} | {q:.2f}% |')
    print('''
Exact gates have no percentage slack. All 576 calls per suite must return valid CPU float64 arrays, exactly 192 shared pairs per cell, degree ≥4 on both sides, weights ≥1e−7 on support, normalization within 1e−9, four residual and derivative arrays within 1e−8, and admissible decoded profiles including library conservation within 1e−7. Every gate passed on both repeats of both suites.

## Docker measurements

Private run and trials scripts record the image tag, 2 CPUs, thread limits, 3 GiB hard memory cap with no additional swap, no network and automatic container removal. The timing below is for test.sh, including worker startup, generation and verification. Peak is the full cgroup high-water mark including setup and smoke. Raw evidence is in results/. The independent copy changes only the generation seed.

| Run | Seed | Reward | Seconds | Peak MiB | 600 s / time |
|---|---:|---:|---:|---:|---:|''')
    for name in tests:
        _,s,peak,r=take(name)
        assert r=='1.0' and sec(s)<=120 and peak<3*2**30
        print(f'| {name} | {20261230 if name.startswith("fresh") else 43172} | {r} | {sec(s):.3f} | {peak/2**20:.1f} | {600/sec(s):.1f}× |')
    assert scores('oracle1')==scores('oracle2') and scores('fresh1')==scores('fresh2')
    print('''
Both reruns agree across all printed cohort entries and summaries to nine decimal places. The two-worker split is fixed by index. No wall-clock score or stochastic convergence criterion is used.

## Wrong controls

Entries after reward give pooled errors in contract order, followed by the number of cohorts exceeding each worst ceiling. Controls live under a-controls/.

| Submission | Reward | RNA | ATAC | dRNA | dATAC | Assay | Failed cohorts by axis |
|---|---:|---:|---:|---:|---:|---:|---|
| nop | 0.0 | — | — | — | — | — | Unchanged modules |
| standalone_bypass | 0.0 | — | — | — | — | — | Separate working API ignored |''')
    for k in controls:
        assert 'reward=0.0' in read(k)
    for k in controls[2:]:
        x=take(k)[0][:5]
        failed=re.search(r'failures \[([^\]]+)',read(k)).group(1)
        assert list(map(int,failed.split()))==[12]*5
        print('|',k,'| 0.0 |',' | '.join(f'{v:.9f}' for v in x),'|',failed,'|')
    print('''
* The static control constructs eight disjoint maximum-weight matchings using both attention directions averaged over time. It runs the exact sparse evaluator.
* The strong baseline uses 160,000 seeded annealing proposals per cell, including paired exchanges, endpoint moves and relocations. It tracks both tilted moments in both directions, then fits nonnegative weights with a constrained nonlinear least-squares refinement and analytic Jacobian.
* The joint refit control solves ridge-regularized nonnegative regressions after each support change, ranks edges by combined weighted column contribution and refines the exact nonlinear objective on the final graph. It tests a coupled solver that recalibrates throughout pruning.

The calibration and controls establish discrimination against these implementations. There was no frontier agent trial. The private verifier includes the intact MIT notice. The public file manifest and anonymity review are in PUBLIC-HANDOFF.md.''')
make()
