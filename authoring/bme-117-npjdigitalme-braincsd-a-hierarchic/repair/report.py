from pathlib import Path
from stats import data
import math,json
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
controls=['verified-'+m for m in 'nop standalone_bypass decoupled_or_static strong_competent_baseline strong_b'.split()]
suites=['7112901','503184251','64077513']
runs=[f'verified-{s}-{i}' for s in suites for i in [1,2]]
def result(n):
    return json.loads((r/n/'result.json').read_text())
def numerical(n):
    return [c for c in result(n)['cases'] if 'error' in c]
def head(n):
    return [100*(1-c['error']/c['ceiling']) for c in numerical(n)]
def fmt(values):
    return ' | '.join(f'{x:.6f}' for x in values)
def row(cells):
    return '| '+' | '.join(map(str,cells))+' |'
lines=[]
def add(s):
    lines.append(s)
add('# Role A repair verification')
add('''
The reference scored 1.0 twice on each of three suites. All five controls scored 0.0. Both strong controls exceeded at least three limits per regime in all twelve regimes. The minimum numerical headroom across all three suites was 19.13%. Five pooled axes stayed within 18–24% in every run. Pooled Change reached 24.65% on the first holdout and 22.16% on the second. The discrepancy is reported without changing limits after either holdout.

## Scope and change

The previous Role C report evaluated an earlier phantom. This repair starts with the Round 1 verifier delivered by Role B. All 12 joint profiles, the two scans per profile, seeds, phantom, instrumentation, scoring reductions, replay and hard checks remain intact. The numerical ceiling file changes. The original oracle rerun in repair/before reproduced 31 failures out of 78. Across the audit pair at 3.5% impulse probability it scored 0.287541 censored RMS.

The public contract describes the scan envelope and exact reductions. PUBLIC-HANDOFF.md gives the independent verifier the joint distributions, including mask overlap, profile jitter, motion, nuisance and noise. Only the verifier gets these row distributions. There are no public realization seeds, targets or stress fixtures.

## System execution

The fixed scanner sends the three echoes through real top-one temporal, polarity and network expert banks. The parent checks the masked calibration against its simulated signal, then gives only that signal and acquisition metadata to the worker. The worker fingerprints inputs and observes both model modules on the call path. audit.py checks both forward definitions against the pinned source by AST and validates all 78 limits and public hashes. Details and scope of the adaptations are in PROVENANCE.md.

The solver jointly estimates event innovations, regional delay, nuisance coefficients and packet trajectories. It propagates event carry through the response basis, differentiates interpolated responses and mixture weights, and applies the motion history operator and its adjoint in a block-preconditioned iterative solve. The old first solve gave full Gaussian weight to impulses. The new nine-step schedule starts with inflated variance and continuous robust weights, then recovers near-unit weights in the ordinary noise range. This reduces early fitting of spikes in weakly observed events. A covariance likelihood selects network components. The refinement propagates their centered profile overlaps to cohort connectivity and compensates subject dispersion for uncertainty. No target access or scan identification is used.

## Spike intervention

Only spike probability changes within this diagnostic. Seeds 7112907 and 7112908 retain the same mask, responses, noise and scanner. The diagnostic also cross-checks temporal and repeat correlations against NumPy. Results in repair/spike.txt.

| Probability | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|''')
for line in (r/'spike.txt').read_text().splitlines():
    _,p,*vals=line.split()
    add(row([p,fmt(map(float,vals))]))
add('''
## Calibration

Five full pilot suites used base seeds 7112901, 4271100, 6598100, 8314600 and 9820000 with the longer iterative schedule in repair/long.py. Each stream uses base plus scan index. The scored solver uses a reduced iteration budget to limit runtime. The two subsequent validation sets became additional calibration draws. Base 39560127 scored 1.0 but left only 9.90% and 10.98% headroom on two Change checks. After the first adjustment, base 86528301 scored 1.0 but three regime checks on Censored and Run still fell below 15% (minimum 13.41%). All draws are retained. Neither is used as the final unseen test.

The final calibration in repair/calibrate.py uses all seven suites. For each axis compute each regime's sample coefficient of variation over draws, then the RMS of those twelve coefficients. In table order the relative deviations are 2.75%, 6.20%, 3.55%, 3.43%, 11.55% and 1.20%. Sharing this variance estimate prevents a chance low-variance pair of scans in one row from dictating its guard. Each row limit is the larger of the observed maximum and its mean times (1 + three relative deviations), divided by 0.81. Each pooled limit is the seven-draw pooled mean divided by 0.79. Ceilings round up to five decimals. Pooled axes bind across the suite. The target is at least four common pooled axes between 18% and 24%, all pooled axes in 15% to 28% and all individual guards at least 15%. Pair guards cover local variation, especially the 144 network changes and errors in long outages, so individual easier pairs can have more margin. Finite draws do not guarantee a bound for every Gaussian realization.

## Offline Docker results

The dev runs use Role B's seeds. Stress changes only the seed base to 503184251 after calibration. Its pooled Change margin was 24.65%, slightly above the 24% target. I kept the limits fixed and added an independent second stress suite at 64077513 to check variation. All three include the exact replay of scan zero after the other 23 scans. Docker uses ARM64 CPU, two cores, no network, no GPU and a 3 GiB cgroup including the grader. Peak is cgroup memory.peak from the run log, independent of the verifier's 0.2 second samples. Time covers test.sh. All matrix, response-space, amplitude, calibration, API, input and replay checks are mandatory gates without a percentage tolerance margin beyond the contract.

| Run | Reward | Checks passed | Failed numerical limits | Regimes failing ≥2 axes | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|''')
info={}
for n in runs+controls:
    obj=result(n)
    c=obj['counts']
    failed=[x for x in numerical(n) if not x['passed']]
    count=sum(sum(x['family']==f'R{i:02}' for x in failed)>=2 for i in range(1,13))
    log=(r/n/'log').read_text().splitlines()
    mem=int(log[-2])
    reward=float(log[-1])
    assert reward==float(n in runs) and mem<=3*1024**3
    tm=next(x for x in log if x.startswith('real')).split()[1]
    m,s=tm.rstrip('s').split('m')
    secs=60*int(m)+float(s)
    info[n]=dict(reward=reward,seconds=secs,peak_bytes=mem,regimes_failing_two_axes=count)
    add(row([n,reward,f"{c['pass']}/{c['total']}",len(failed) if numerical(n) else 'unreached',count if numerical(n) else 'unreached',secs,mem]))
add('''
Nop leaves the legacy mask call untouched. Standalone computes a separate regression and FC archive outside the wrapper. Both stop at the legacy interface. Static uses weighted basis and nuisance regression. The strong competent baseline estimates robust packet histories then fits transit and covariance with propagated uncertainty. The additional Role B baseline uses grid delay initialization, alternating packet and parcel fits, projected delay updates, innovation whitening and ordered pair matching.

| Control | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|''')
for n in controls[2:]:
    add(row([n,fmt(data(n)[-6:])]))
for s in suites:
    n=f'verified-{s}-1'
    assert result(n)['cases'][:-1]==result(n[:-1]+'2')['cases'][:-1]
    h=head(n)
    print(s,min(h),max(h),h[-6:])
    add(f'''
## Base {s}

Both executions have identical scan errors and numerical comparisons. Each cell gives RMS and headroom 100 × (1 − RMS / ceiling). Minimum across 78 limits is {min(h):.3f}%.

| Row | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|''')
    for i in range(0,78,6):
        add(row([numerical(n)[i]['family']]+[f"{x['error']:.6f} ({y:.2f}%)" for x,y in zip(numerical(n)[i:i+6],h[i:i+6])]))
for s in suites:
    audit=(r/f'physics-{s}.txt').read_text().splitlines()
    assert len(audit)==25 and audit[-1].startswith('max calibration error')
    add(f"\nThe independent scanner audit for {s} passed for all 24 scans. Maximum absolute calibration residual before masking was {audit[-1].split()[-1]}. It also checked library definiteness, basis rank, motion fractions at both displacement extremes and repeat correlation via a sum of centered Gram matrices.")
add('''
## Reproduction

Run bash repair/final.sh and bash repair/spike.sh and bash repair/physics.sh from the authoring directory, then python3 repair/verify.py and python3 repair/report.py. The build uses the authorized dev tag. Remove it after verification. The per-run subdirectories hold verifier JSON, logs and exact test copies. r2-freeze.sha256 covers the complete task. B and C records are historical. This verification uses Docker directly.''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
h=[x for n in runs for x in head(n)]
# At least four common tight continuous axes, all six below the hard cap.
assert min(h)>=15 and all(15<=x<=28 for n in runs for x in head(n)[-6:])
assert sum(all(18<=head(n)[k]<=24 for n in runs) for k in range(-6,0))>=4
assert all(info[n]['regimes_failing_two_axes']>=4 for n in controls[-2:])
worst=max(info[n]['seconds'] for n in runs)
assert worst<=120
status={k:seed[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',platform='linux/arm64',oracle_results_identical=True,metric_count=78,pooled_headroom_percent={s:head(f'verified-{s}-1')[-6:] for s in suites},gpu_required=False,commit_sha=seed['head_sha'],real_system_mechanisms=json.loads((r/'original/A-STATUS.json').read_text())['real_system_mechanisms'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=info[controls[-2]]['regimes_failing_two_axes'],minimum_headroom_percent=min(h),runtime_factor=600/worst,runs=info)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
