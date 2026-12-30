import ast
import json
from pathlib import Path

a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
spec = json.loads((a/'seed_spec.json').read_text())
inputs = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse((t/'tests/grade.py').read_text()).body if isinstance(n,ast.Assign) and n.targets[0].id in ('POOL','WORST','SEED')}
pool,worst = inputs['POOL'],inputs['WORST']
def read(name):
    raw=(a/'records'/(name+'.log')).read_text().splitlines()
    events=[json.loads(line) for line in raw if line.startswith('{')]
    assert float(raw[-1]) == float(name.startswith('oracle'))
    if not events:
        assert any('Starter module unchanged' in line for line in raw)
        return None
    assert len(events)==13
    assert all(e['bounded'] and e['calls']==32 for e in events[:-1])
    return events, float(raw[-3].split()[1]), int(raw[-2])/2**20

dev,repeat,held,held_repeat=[read('oracle-'+suffix) for suffix in ('dev-1','dev-2','independent-3','independent-4')]
assert dev[0]==repeat[0] and held[0]==held_repeat[0]
labels=['Tissue','Detail','Intermediate','Risk']
names=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
controls=[read(name+'-dev-2') for name in names]
test=controls[-1][0][:-1]
def failed(row):
    return [labels[i] for i,e in enumerate(row['values']) if e>worst[i]]
count=sum(len(failed(row))>=2 for row in test)
assert count>=4
def fmt(x): return f'{x:.8g}'
report='''# Round 0 engineering report

## Fit and design

The Stage 0 gate passed for the reduced CPU formulation. The full-resolution published checkpoint exceeds the GPU allowance. The repository supports a smaller synthetic CPU path. We benchmark inference numerics on an atlas-conditioned distribution using the source operators, with no patient scans or checkpoint. The score measures preservation of a specified stochastic draw, its path and spatial risk. There is no inference about real-world utility or the paper's population-level scores. See PROVENANCE.md for precise source boundaries.

The 12 registered T1 phantoms combine folded cortical and white matter surfaces, a medial cleft, paired ventricular horns, partial volume, focal deficits, age, bias fields, deformation, through-plane blur and variable noise. The 24 × 32 × 32 and 24 × 32 × 40 grids vary the coefficient count between 24,576 and 30,720. The noise draw and phantom phases change with the seed. The hidden service computes subband-dependent local variance from tissue occupancy, interface energy, acquisition blur and noise.

Every probe runs the real six-statistic network on eight noisy bands plus HF energy. Its last layer is calibrated by a deterministic ridge solve on 384 separate synthetic states labelled with the analytic posterior variance of a two-component Gaussian interpolation. The small readout calibrates uncertainty only. Current log variances, age and depth modulate the upstream in-plane and depth attention stages on spatial patches. Attention, current evidence and uncertainty set the mixture odds. The conditional velocity head uses the resulting soft component assignment for each coefficient. The same log variance weights a spatial velocity diagnostic. This couples the solver's trajectory, endpoint and risk integral. The conditional head and atlas are benchmark adaptations. We do not use a random untrained full-size denoiser.

The submitted driver must use the protected transform and synthesis class. The grader checks protected hashes and requires edits to both starter modules. It uses an isolated Python worker and a binary tensor pipe without pickle. Only the parent holds the service and reference in memory. It counts every query, checks shapes, finite values, times, state range and output bounds, and scores returned fields independently. The worker checks each loss field against the prescribed density. Functional isolation assumes compliance with the benchmark rules. A malicious root user remains outside its security scope.

## Numerical evidence

The reference solution integrates in the moving, standardized atlas frame. A logarithmic time coordinate depends on the local variance floor. It reserves 14 intervals before the monitor and 17 after, deriving quadrature weights from moments on up to five nodes. It recomputes earlier interval weights as observations arrive, including the integral at the intermediate time. The risk and final coefficients share all 32 evaluations. This allocation trades late directional accuracy against early trajectory and diagnostic accuracy.

Ground truth uses a separate float64 DOP853 tableau in the original coefficient basis with 8 and 16 steps on a fixed compressed clock, 288 calls. A 540-call refinement gave maximum discrepancies of 5.19e-8, 2.23e-7, 1.75e-7 and 1.53e-5 respectively across the development suite (refine.log, last row per case). The dense reference starts from a clone, so the input draw is preserved. In probe_check.py on case 3 at t=0.97, removing the uncertainty output, spatial projection or depth projection changed velocity RMS by 0.01888, 0.05114 and 0.03373 respectively. The rectangular transform round trip had maximum absolute error 7.77e-16. See operator-check.log.

## Final mechanical checks

run.sh uses the authorized ARM64 base and dev tag, two CPU cores with all four thread environment variables set to two, no network or GPU, automatic container removal and a 3 GiB memory cap. The reference and worker each use one PyTorch thread. The actual task allocation is 4096 MiB, zero GPUs. The image adds no packages. Verification used Docker directly with the same /workspace, /solution, /tests and reward layout. No separate Harbor agent trial was run.

Development used seed 98741. Calibration used disjoint draws. A pilot with seed 185322703 led to tightening the intermediate worst-case ceiling. The final held-out seed was drawn independently and recorded in holdout.seed. Only the seed changes in grade_fresh.py. The same frozen solution and pooled targets were used throughout the holdout checks. The individual intermediate limit was rounded down from 2.19e-5 to 2.18e-5 for final verification. Both pairs of final traces have exactly equal per-volume values and call counts. Records are oracle-dev-1/2 and oracle-independent-3/4.

'''
report+=f"Final held-out seed {int((a/'holdout.seed').read_text())}. Headroom is 100 × (1 − measured / ceiling). For the individual lock the measurement is the largest of the 12 errors.\n\n"
report+='| Axis | Lock | Limit | Dev | Margin | Held out | Margin |\n|---|---|---:|---:|---:|---:|---:|\n'
for key,limits in [('pooled',pool),('worst',worst)]:
    for i,lim in enumerate(limits):
        u,v=[experiment[0][-1][key][i] for experiment in (dev,held)]
        x,y=[100*(1-r/lim) for r in (u,v)]
        assert all(15<=r<=24 for r in (x,y))
        report+=f'| {labels[i]} | {key} | {fmt(lim)} | {fmt(u)} | {x:.2f}% | {fmt(v)} | {y:.2f}% |\n'
report+='\n| Run | Reward | Verify seconds | Timeout multiple | Cgroup peak MiB |\n|---|---:|---:|---:|---:|\n'
for k,(_,sec,mb) in zip(['Dev 1','Dev 2','Held out 1','Held out 2'],[dev,repeat,held,held_repeat]):
    assert sec<=120 and mb<3072
    report+=f'| {k} | 1.0 | {sec:.2f} | {600/sec:.1f}× | {mb:.1f} |\n'
report+='''
All 48 cases passed the hard conditions, including 32/32 calls per volume, finite signed coefficients, full density checks, valid query domain, displacement at most three standardized units at both times and integrated cost at least −5. Device memory usage was zero. The call allowance is a fixed discrete resource. It has no spare evaluations.

## Negative controls

Every control used the final dev image. Neither numerical control violated the hard bounds. Both were rejected by the accuracy checks. Entries below are pooled errors, with the last column counting cases exceeding at least two individual limits.

| Control | Reward | Tissue | Detail | Intermediate | Risk | Cases |
|---|---:|---:|---:|---:|---:|---:|
'''
for name,item in zip(names,controls):
    if item is None:
        report+=f'| {name} | 0.0 | unchanged modules | — | — | — | preflight |\n'
    else:
        events=item[0]
        report+=f'| {name} | 0.0 | '+ ' | '.join(map(fmt,events[-1]['pooled']))+' | '+str(sum(len(failed(row))>=2 for row in events[:-1]))+'/12 |\n'
report+='''
- nop leaves the workspace untouched.
- standalone_bypass installs a working independent solver and inverse transform outside the required modules. Its outputs matched the integrated strong control to 8.89e-16 or better on the rectangular operator check. The unchanged source files still triggered rejection.
- decoupled_or_static follows the nominal Gaussian path with midpoint quadrature of the actual spatial diagnostic at 32 times. It omits context feedback.
- strong_competent_baseline analytically removes Gaussian drift, uses a logarithmic tail mesh, splits exactly at 0.9, and performs eight coupled classical fourth-order steps with risk evaluated at every stage. It spends three steps before and five after the monitor. This is a full-budget solver with no missing outputs. These results establish control discrimination only. An independent frontier agent trial remains a separate evaluation.

| Case | Strong control individual failures |
|---:|---|
'''
for row in test:
    report+=f"| {row['case']} | {', '.join(failed(row))} |\n"
report+='''
## Contract audit

The contract specifies voxel and coefficient origins, parity and sign, orientation, scaling, absence of padding or cropping, all band indices, time endpoints, the intermediate instant, no causal ordering constraints, the continuous risk measure, masks, reduction order, exact ties, tensor types and tolerances. There is one dummy-field smoke check. PUBLIC-HANDOFF.md covers every public byte. The test distribution carries the original collective MIT notice outside the agent build context.
'''
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['separable orthonormal 3D Haar analysis and synthesis','higher-order state-dependent band uncertainty and spatial risk','factorized intra-slice and depth attention','budgeted conditional velocity integration on T1 phantoms'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
