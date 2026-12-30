from verify_runs import a,logs,controls,run,task
from summarize import read
from margins import table
import json,hashlib
run()
def load(name):
    return read(logs/(name+'.log'))
seed=int((logs/'heldout_seed').read_text())
report=[(logs/'intro.md').read_text()]
def line(x=''):
    report.append(x)
line("""## Calibration and revalidation

An early holdout with seed offset 811375193 exposed a one-sample alignment error in regime 10. This run remains in `r1/pre_repair.log`. The solver now uses the shared-knot residual to identify suspect epochs and compares more candidate phases in those epochs. The previously failed shift and all other shifts pass on replay. That set became a regression test. A second pilot with offset 119312851 passed, but the maximum active first-difference RMS margin was 12.96%. The original active RMS mixed the error of packet interpolation into a measurement of ordinary movement. The final active metric uses first-difference MAE on received active pairs. Every missing sample is still scored by lost RMS and downstream views. A further pilot (offset 203086609) passed but raw active and lost errors varied with the motion intensity and the difficulty of the missing intervals. Its worst active margin was 12.03%. The final contract therefore measures the relative change error against clean change magnitude, and the gap error against the interpolation difficulty of the actual gaps with ideal endpoints. Quadrature floors keep denominators positive. Both scales are fixed independently of X. The signal generator and solver stayed fixed during the change to relative errors. All calibration and regression sets are separate from the final validation.

The oracle does not import the verifier. Development uses shift seeds 479300 through 479311 and probe seed 479007. The final validation offset was drawn after freezing the task. It changes all thirteen seeds and nothing else. Each validation call uses the same array rules, frozen files, runtime instrumentation, physical model and scoring code.""")
line(f"\nThe validation offset is {seed}, recorded in `r1/final/heldout_seed`. `r1/final/frozen.sha256` covers the public files, verifier and installed solution sources. `verify_runs.py` checks the hashes, exact replay, two-run agreements, negative controls, headroom and runtime.")
line("""
## Docker evidence

| Run | Reward | Checks passed | Elapsed s | Peak RSS MiB | 540 s / elapsed |
|---|---:|---:|---:|---:|---:|""")
runs={}
for name in ['dev1','dev2','fresh1','fresh2','correction']+controls:
    d,r,c=load(name)
    n=d['counts']['pass']
    t=d['elapsed_sec']
    rss=d['peak_rss_mib']
    line(f'| `{name}` | {r:.1f} | {n}/23 | {t:.3f} | {rss:.2f} | {540/t:.2f}× |')
    runs[name]=dict(reward=r,passed=n,elapsed_sec=t,rss_mib=rss,failed_regimes=sum(not x['pass'] for x in c))
line("""
The five required control sources are in `a-controls/`. All five ran the actual verifier. Each scored result log in `r1/final/` contains the JSON, numeric reward and cgroup peak in bytes. Runtime above is the verifier's internal elapsed time. Headroom uses the inner 540 s deadline, stricter than the 600 s outer limit. The 1280 MiB RSS check includes the evaluator.

* The recovered winner still passes the integration checks. Every shift breaches all six error limits.
* The upgraded baseline keeps the full fractional alignment, shared-knot fit and iterative two-state inverse. A band-limited pilot, repeated impulse screening, cubic gap repair and local multiaxis Wiener attenuation replace the final covariance-based estimation. This control preserves both views and the readout. It improves the mean movement-change error from 0.0973 to 0.0888, but its mean gap error rises from 0.437 to 1.386. It misses four pooled limits.
* The decoupled control keeps synchronization, continuous knots, nonlinear reference channels, precision refit and gap posterior. It assumes the coupling is independent of wrist motion.
* The standalone estimator produces the same 72 reported shift errors as the oracle through an alternate module. It fails the required preprocessing entry points even with correct numeric outputs.
* The untouched starter stops at the missing restore method. Its recorded exceptions come from the real call path.

| Source | Regimes failed | Pooled limits failed | Quiet | Active | Lost | A | D | P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for name in ['dev1']+controls:
    d,r,c=load(name)
    values=table(d)
    failures=sum(x[3]<0 for x in values)
    line(f"| {name} | {sum(not x['pass'] for x in c)}/12 | "+(f'{failures}/6 | '+' | '.join(f'{x[1]:.6g}' for x in values) if values else 'unavailable | — | — | — | — | — | —')+' |')
line("""
## Error ceilings

Each margin is 100 × (1 − error / ceiling). The pooled error is the unweighted mean over twelve shifts. The individual column reports the largest error across the twelve independently enforced ceilings. Both repeats agree for all 72 errors in each battery. Values below are rounded only for presentation.""")
head=[]
for group,title in [('dev','Development'),('fresh','Held-out validation')]:
    line(f"""
### {title}

| Error | Mean | Limit | Margin | Worst shift | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|""")
    for k,m,l,mp,c,h,cp in table(load(group+'1')[0]):
        line(f'| {k} | {m:.8g} | {l} | {mp:.2f}% | {c:.8g} | {h} | {cp:.2f}% |')
        head.extend([mp,cp])
line("""
## Reproduction

Use `./reproduce` from this private directory on the ARM64 host for a full sequential rerun. It replaces the corresponding logs. For individual runs, use `./build`, `./run replay`, `./run oracle`, `./run oracle "bash /check/stress.sh $(cat r1/final/heldout_seed)"` and `./controls`. Repeat the two oracle commands to compare metrics. Run `./run oracle 'python3 smoke.py && python3 /check/physics.py && python3 /check/trace.py'` for the scalar comparison and hooks. The private runner uses disposable containers, no network, a 3 GiB cgroup without swap and all four two-thread settings. The build tag is `bmebench-a-bme-186-miccai-melon-multimodal-mixture-of:r1`. Remove it after testing.

As an independent arithmetic check, `verify_runs.py` parses the public table, recomputes all six aggregate comparisons and checks the two scaled errors against saved raw results and the separate mask calculation in `check/severity.py`. The public handoff lists SHA-256 digests for the eleven public files. The anonymity scan covers the task tree, including private test and solution text. The private provenance record, transcript replay, controls and results remain outside the task. The synthetic shifts and two seed batteries qualify this benchmark only. They do not establish generalization to all seeds or real patients.
""")
(a/'A-REPORT.md').write_text('\n'.join(report))
base=json.loads((a/'r0/A-STATUS.json').read_text())
base.update(status='ready_for_b',round=1,real_system_mechanisms=[
'frame-wise fractional reference delay and continuous cross-axis lag history',
'clean-motion-conditioned contact direction and load with memory across receiver faults',
'robust drift regression and conditional wrist waveform recovery',
'overlapping temporal statistics, log spectra and frozen sparse-expert fusion'],
wrong_controls_failed=len(controls),strong_baseline_failed_regimes=runs[controls[1]]['failed_regimes'],
r0_winner_reward=runs['r0_winner']['reward'],validation_seed_offset=seed,
binding_headroom_pct=[round(min(head),4),round(max(head),4)],
runtime_headroom_x=round(540/max(runs[n]['elapsed_sec'] for n in ['dev1','dev2','fresh1','fresh2','correction']),3),
runs=runs)
(a/'A-STATUS.json').write_text(json.dumps(base,indent=2)+'\n')
