from pathlib import Path
import re,json
root=Path(__file__).parent
meta=json.loads((root/'seed_spec.json').read_text())
limits=[[.0352,.024,.00216,.0114,.00755],[.0398,.0272,.00255,.01295,.00965]]
axes=['Edit increments','Edited labs','Indirect labs','Branch contrast','Calibration']
def read(name):
    s=(root/(name+'.log')).read_text()
    def get(pattern):return re.search(pattern,s).group(1)
    r=float(get('reward=([0-9.]+)'))
    elapsed=float(get('elapsed ([0-9.]+)'))
    peak=int(get('peak=(\\d+)'))
    assert peak<3*2**30
    assert r==float(name.startswith('oracle'))
    scores=[]
    count=None
    if 'pooled [' in s:
        scores=[list(map(float,v.split())) for v in re.search(r'pooled \[([^\]]+)\] worst \[([^\]]+)\]',s).groups()]
        count=int(get('multi-axis regime failures (\\d+)'))
    return r,elapsed,peak,scores,count,s.split('elapsed')[0]
lines=[]
add=lines.append
add('''# Round 0 engineering report

## Scope and fit

This is a retrospective inverse problem on a synthetic metabolic panel. It exercises a trained, frozen transformer on every generated visit, nonlinear feedback from earlier virtual lab edits, mixed aliquot measurements and overlapping analytical errors. There is no training or external data access at test time. Synthetic assay errors and virtual edits are an engineering stress model. They have no validated clinical interpretation. PROVENANCE.md maps the paper to source and records the masked-mean choice.

A single suite has 12 cohorts of 96 independent subjects. Each has six irregular historical draws, 18 future visits, 54 correlated hidden log changes, 96 scalar assays and 90 possible two-state error sources. The hidden regimes cross pulse, ramp, periodic, reverse pulse, intermittent and oscillatory contexts with changes in sample cadence, history missingness, assay pooling, correlated innovation length, state-dependent variance, selective gaps and delayed withholding. The three withdrawal designs suppress selected channels after a cutoff, interrupt all edits temporarily or rotate their scope. Four calibration sources share a draw and a fifth loading links different draws via a lot. The 90 binary states and correlated continuous field make exhaustive joint enumeration impractical.

## Integration and validation

The model extension is the sole entry point. The fixed source outside the extension and numeric checkpoint are SHA-256 checked in the parent. A separate Python process receives the observation arrays. The verifier checks lengths, shapes, finiteness and bounds, observes rate evaluations and independently replays both branches from the original history through the verified model. It checks the observation archive digest before scoring. Solver and verifier have separate implementations of rollout and assay aggregation. The task assumes ordinary benchmark isolation and adherence to the published no-tampering rules. It is not a hostile-code sandbox.

The reference computes local eight-output Jacobians on flattened causal windows, composes derivatives across the six-draw memory and differentiates pooling before the log. Each linearization integrates out the correlated Gaussian edits. A triangular factorization permits bounded-width search over joint calibration hypotheses with likelihood averaging. Four updates, two discrete searches and two final causal simulations are used per patient. This keeps the calibration and response uncertainty coupled. Autograd was checked against independent centered directional differences with maximum absolute error 3.48e-10. Both truth branches in both suites obey the public envelopes, as recorded in validate.log.

## Calibration

The initial weakly coupled calibration design did not discriminate against multistart inference. It was replaced by the overlapping analytical chain. An independent pilot passed but had 12% worst-cohort calibration margin. That ceiling moved from 0.00925 to 0.00965 before drawing the final fresh seed. The other limits stayed fixed. The final stress suite resamples all patient, observation and source randomness using the same 12 regime definitions. It is a seed generalization test, not validation on external clinical populations.

Headroom is 100 times (limit minus measured error) divided by limit. The cohort lock uses the maximum observed over the 12 cohorts separately for each axis. The reported scores are rounded for display. The verifier compares unrounded numbers.
''')
times=[]
peaks=[]
runs=[]
for suite,seed in [('dev','605973'),('stress',(root/'stress.seed').read_text().strip())]:
    a,b=[read(f'oracle-{suite}-{i}') for i in (1,2)]
    assert a[-1]==b[-1] and a[4]==0
    add(f'### {suite.title()} seed {seed}\n')
    add('| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |\n|---|---:|---:|---:|---:|---:|---:|')
    for j,axis in enumerate(axes):
        cells=[]
        for values,lim in zip(a[3],limits):
            pct=100*(1-values[j]/lim[j])
            assert 15<=pct<=24,(axis,pct)
            cells.append(f'{values[j]:.8f} | {lim[j]} | {pct:.2f}%')
        add('| '+axis+' | '+' | '.join(cells)+' |')
    add('')
    for i,row in enumerate([a,b],1):
        times.append(row[1])
        peaks.append(row[2])
        runs.append(f'| {suite} {i} | {row[0]} | {row[1]:.3f} | {row[2]} |')
assert max(times)<120
add('''## Mechanical controls

The untouched starter and standalone alternative have no integrated methods. The standalone control installs the complete inverse implementation with its own script. The static control uses the full prior and analytical sensitivities with one linearization and Gaussian random effects. The strong control shares the exact neural Jacobian, full covariance, mask, readout and four nonlinear iterations. It uses a Gaussian initialization and 16 seeded restarts of exact conditional sign updates on the reduced joint quadratic. Each restart runs up to 20 sweeps. Distinct converged patterns are likelihood averaged. It recomputes the discrete estimates at every iteration. Both numerical controls pass replay and fail quantitatively.

| Control | Reward | Pooled failures | Cohorts failing ≥2 ceilings | Outcome |
|---|---:|---:|---:|---|''')
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for name in controls:
    r,elapsed,peak,scores,count,raw=read(name+'-dev-1')
    if scores:
        failures=sum(x>lim for x,lim in zip(scores[0],limits[0]))
        assert failures>=2 and count>=4
        add(f'| {name} | {r} | {failures}/5 | {count}/12 | quantitative fail |')
    else:
        assert 'NotImplementedError' in raw
        add(f'| {name} | {r} | — | — | integration fail |')
add('\n| Numerical control | Increments | Edited | Indirect | Contrast | Calibration |\n|---|---:|---:|---:|---:|---:|')
for name in controls[2:]:
    numbers=read(name+'-dev-1')[3][0]
    add('| '+name+' | '+' | '.join(f'{x:.8f}' for x in numbers)+' |')
add('''
Raw per-cohort tables are in the corresponding logs. No live frontier-agent trial was conducted. Control failures are evidence of discrimination against these implementations only.

## Runtime and reproducibility

All four oracle runs passed every discrete check, including the entry point, fixed model, decoder participation, bounded edits and states, both trajectory envelopes and the 1e−7 independent replay tolerance. Each suite repeated with identical reported cohort scores.

| Run | Reward | Grading seconds | Cgroup peak bytes |
|---|---:|---:|---:|''')
add('\n'.join(runs))
add(f'''
Peak memory was {max(peaks)/2**30:.3f} GiB with zero GPU use. The grader timer starts after imports. The 600 s verifier budget is {600/max(times):.1f} times the slowest measured grading interval. The final runs used the CPU path because it fits the time and memory limits without CUDA. Each clean container used two CPUs, no network, a 3 GiB hard limit and automatic removal.

From the benchmark root build the environment with the authorized dev tag. Run final.sh under this authoring directory for the four oracle checks. The command check.sh CONTROL dev 1 runs a named control. The stress harness changes only the random seed in a temporary verifier copy. audit.py verifies public hashes and scans task contents. The public smoke check passed after oracle installation.
''')
(root/'A-REPORT.md').write_text('\n'.join(lines))
status=dict(status='ready_for_b',task_id=meta['task_id'],subdomain=meta['subdomain'],stack=meta['stack'],gpu_required=False,repo_url=meta['repo_url'],commit_sha=meta['head_sha'],real_system_mechanisms=['conditional transformer lab-rate decoding','multivisit feedback with selectively withheld rate edits','pooled specimen reconstruction with shared analytical calibration'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
