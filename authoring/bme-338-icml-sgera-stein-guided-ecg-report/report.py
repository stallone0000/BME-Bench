from pathlib import Path
import ast, json, re, sys
t=Path(sys.argv[1])
meta=json.load(open('seed_spec.json'))
def read(file):
    return Path('verified/'+file).read_text().splitlines()
def parse(file):
    lines = read(file)
    runs = {}
    for line in lines:
        a = line.split()
        if len(a)==7 and (a[0].isdigit() or a[0] in ('mean','peak')):
            runs[a[0]] = list(map(float,a[1:]))
        if line.startswith('second geometry'):
            runs['second'] = [float(a[2])]
    return runs
def runtime(file):
    a,b = re.search(r'real\s+(\d+)m([0-9.]+)s',' '.join(read(file))).groups()
    return 60*int(a)+float(b)
def datafile(suite,i):
    return f'oracle-{suite}-{i}.txt'
def vec(x):
    return ' | '.join(f'{v:.6f}' for v in x)
def table(title):
    return f'\n| {title} | Timing | Spatial | Report | Pair | Geometry | Review |\n|---|---:|---:|---:|---:|---:|---:|\n'
src=(t/'tests/verify.py').read_text()
assert Path('independent.py').read_text()==src.replace('207431','324719307')
def array(name):
    return ast.literal_eval(re.search(name+r' = np.array\((\[.*?\])\)',src).group(1))
caps={'mean':array('CAP'),'peak':array('LOCAL'),'second':[.222]}
names=['timing','spatial','report','pair','geometry','review']
def viol(v,limits):
    return [n for n,x,y in zip(names,v,limits) if x>y]
suites=['dev','independent']
obs={}
text="""# Role A verification

## Scope and implementation

The CPU task recovers interpretable ECG and report projections after a broken bijective join. Each suite contains 23,040 synthetic subjects and 161,280 beat panels, with 8 independent leads and 200 samples per beat. The target has three timing coordinates plus a frontal angle and lateral T and ST amplitudes. Shared physiology generates related but distinct near-neighbours. Reports have batch bias, outliers, omissions and quantization. No private data, checkpoint, patient diagnosis, language parsing or stochastic pretraining is used.

See PROVENANCE.md for the paper and pinned sources. The fixed part of utils_builder.py contains the upstream adaptive median bandwidth, chunked log radial kernel, score kernel and three-way off-diagonal objective, with identifiers neutralized. The verifier checks this prefix against SHA-256 and executes it in its own process. It accepts only projections from the module's Projector subclass. Assignment uses columns restored to original report order. Both hidden correspondence and the true shape matrix remain in the evaluator. One batch at a time crosses the worker pipe. The worker and verifier run in the same container. The integrity check assumes compliance with the ban on accessing hidden files.

The reference aligns triggers across precordial leads and robustly combines channel and beat evidence. It jointly fits overlapping components and baseline using a bounded iteratively reweighted nonlinear least-squares model with analytic derivatives. Limb regression resolves the frontal vector. A masked heavy-tailed correspondence likelihood alternates calibration with doubly normalized weights. The estimate of T visibility affects pairing. Fractional assignments carry uncertainty into imputation and both sets of projected coordinates. Two deterministic gradient steps use the actual upstream kernels for soft pair loss and three-way shape alignment. The grader separately invokes the same fixed operators against true pairing and anatomy. Increasing separation can lower retrieval loss while distorting calibrated distances. Excessive averaging of close neighbours reduces confidence and can merge distinct records.

## Calibration and independence

The initial 24-batch pilot's pure mislink ceiling failed a stress draw (12.30% against 11.7%). The final task counts every wrong link plus uncertain correct links requiring review. It also scores observed and missing fields with differential weights and compares both modalities to clean geometry. Thirty batches per site reduce sampling noise. An initial baseline audit found just three sites violating multiple uniform local ceilings. A second-largest geometry limit now demands broad consistency in addition to the absolute worst-case limit. The reference was unchanged by that grading check. Development seed 207431 and auxiliary calibration seed 897015639 are distinct from independent seed 324719307. The latter had no role in fitting the solver. It was run before and after adding the second-site check. The independent verifier differs only in its seed literal. All listed runs below use the final check.

Private case indices 0–11 stress mixed acquisition, baseline wander, myoelectric interference, motion transients, lead failure, trigger jitter, noisy reporting, sparse reporting, calibration shift, close morphological neighbours, power-line contamination and combined faults respectively. Case mix also shifts by latent coordinate and sign. The public smoke is a single artificial shape check. Harbor parsed the CPU manifest, and the reference passed the smoke.

## Final measurements

Each invocation used a fresh offline ARM64 container under the authorized dev tag, two CPUs, all four requested thread variables at 2, and a 3 GiB memory and swap ceiling. No GPU requested. Times include launch and installation. Memory is cgroup memory.peak. Tests were run directly in Docker. No frontier-agent trial is claimed.

| Suite | Repeat | Reward | Seconds | Peak MiB | Timeout ratio |
|---|---:|---:|---:|---:|---:|
"""
for s in suites:
    a,b=[read(datafile(s,i)) for i in (1,2)]
    assert a[:-1]==b[:-1] and a[-2]=='1.0'
    obs[s]=parse(datafile(s,1))
    for i in (1,2):
        secs=runtime(f'{s}-{i}.out')
        mib=int(read(datafile(s,i))[-1])/2**20
        assert secs<=120 and mib<=3072
        text+=f'| {s} | {i} | 1.0 | {secs:.3f} | {mib:.1f} | {600/secs:.1f}× |\n'
text+="""
All 12 regime vectors, aggregates, second-site values and rewards match exactly within each pair of repeats. The hard format checks are binary. Both suites passed every shape, finite-value, value-range and module-integrity requirement.

Headroom is 100 × (limit − observed) / limit. Peak means the worst regime separately on each axis. Review counts discrete decisions and is reported as a fraction. No pre-comparison rounding.

| Lock | Axis | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for group,limits in caps.items():
    for j,limit in enumerate(limits):
        name='geometry' if group=='second' else names[j]
        text+=f'| {group} | {name} | {limit:.3f} |'
        for s in suites:
            val=obs[s][group][j]
            margin=100*(1-val/limit)
            assert 15<=margin<=24,(group,name,s,margin)
            text+=f' {val:.7f} | {margin:.2f}% |'
        text+='\n'
text+="""
## Mechanical controls

| Control | Reward | Evidence |
|---|---:|---|
"""
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for c in controls:
    f=c+'-dev.txt'
    assert read(f)[-2]=='0.0'
    if c in controls[:2]:
        assert 'NotImplementedError: Implement both projections' in read(c+'.out')
        msg='Untouched projection method raised on the first real call.' if c=='nop' else 'A complete alternative in standalone.py was never selected. The required module remained unimplemented.'
    else:
        rows=parse(f)
        msg='Pooled failures in '+', '.join(viol(rows['mean'],caps['mean']))+'.'
    text+=f'| {c} | 0.0 | {msg} |\n'
text+="""
The static control shares robust joint waveform fitting but treats reporting as a separate, mean-corrected nearest-record fill. The strong control uses the robust synchronization stage, banked variable projection for P/QRS/ST/T with fitted trends, limb regression, iterated robust offset estimation, masked pseudo-Huber costs, soft transport, exact assignment and confidence-weighted fusion. Both return valid complete projections on all batches.
"""
for c in controls[2:]:
    rows=parse(c+'-dev.txt')
    text+=table(c.replace('_',' '))
    for key in ['mean','peak']:
        text+=f'| {key} | {vec(rows[key])} |\n'
text+="""
Strong control by regime, with local violations. The largest geometry value receives the absolute 0.255 ceiling. All others must meet 0.222. This gives the control the full permitted exception.
"""
text+=table('Site').replace('Review |','Review | Violations |').replace('---:|\n','---:|---|\n')
sites=[rows[str(i)] for i in range(12)]
largest=max(x[4] for x in sites)
multi=0
for i,v in enumerate(sites):
    limits=caps['peak'].copy()
    if v[4]<largest:limits[4]=.222
    failed=viol(v,limits)
    multi+=len(failed)>=2
    text+=f'| {i} | {vec(v)} | {", ".join(failed)} |\n'
assert multi>=4
text+=f'\nThe strong control violates at least two local axes in {multi} of 12 regimes. Full numeric logs and run times are in verified/. Reproduction uses finish, check_smoke smoke, controls and blind from this private directory. Remove the dev image afterward.\n'
Path('A-REPORT.md').write_text(text)
status=dict(status='ready_for_b',task_id=meta['task_id'],subdomain=meta['subdomain'],stack=meta['stack'],gpu_required=False,repo_url=meta['repo_url'],commit_sha=meta['head_sha'],real_system_mechanisms=['multi-lead beat morphology inference','shuffled structured report reconciliation','adaptive bidirectional log-kernel retrieval','score-kernel distribution alignment','global assignment and confidence review'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
