from pathlib import Path
import json,re
import os
from io import StringIO
os.chdir(Path(__file__).resolve().parent)
log=StringIO()
def say(*args):print(*args,file=log)
def read(name):return Path(name+'.log').read_text()
def parse(name,key):
    line=next(s for s in read(name).splitlines() if s.startswith(key+' '))
    return list(map(float,line.split()[1:]))
def wall(name):
    m,s=re.search(r'^real\s+(\d+)m([.\d]+)s',read(name),re.M).groups()
    return 60*float(m)+float(s)
def peak(name):return int(next(line for line in read(name).splitlines() if line.isdigit()))
def reward(name):
    return next(line for line in read(name).splitlines() if line in ['0.0','1.0'])
def digest(name):
    return [line for line in read(name).splitlines() if line.split() and line.split()[0] in ('regime','pooled','peak')]
axes=['Field (Hz)','Multicoil','Image','Detail','Gain']
pool=[.503,.108,.096,.237,1.13]
cap=[.63,.131,.128,.328,1.53]
names=['dev-1','dev-2','blind-1','blind-2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for name in names:
    assert reward(name)=='1.0' and len(digest(name))==14
    assert wall(name)<=120 and peak(name)<3*2**30
for name in controls: assert reward(name)=='0.0'
assert digest(names[0])==digest(names[1]) and digest(names[2])==digest(names[3])==digest('validation')
say("""# Role A report

## Fit and scope

Ready for independent review. This is a single CPU calibration problem for tracked multichannel GRE. The linked full manuscript and official checkout contain a local physical signal correction stage that can be exercised offline without the demonstration volumes. See PROVENANCE.md for the source mapping and scope. No prior B or C review existed.

Each graded scan has 20 readouts, 32 samples per readout and eight complex channels. The 12 profiles include stepped poses, rapid transitions, breathing-like oscillations and irregular continuous motion combined with changes in receiver phase, field curvature, focal susceptibility, TE, phase contamination, and noise. Profiles 4 and 6 use six replicates each to reduce the variation seen in high-field pilot errors. The others have three each. The pooled score weights profiles equally.

A direct nonuniform Fourier simulation of a complex skull, cortex, tissue compartments and focal structures supplies withheld raw data. Within one shot there is a single object pose. The scanner demodulates translation and handles the rotated frequencies. The worker receives only the calibrated maps, geometry, scout, echo information and corrupted navigators. The reference profiles out common navigator phase, fits a global and radial spatial basis, and iteratively reweights wrapped echo residuals. It fits complex local operators using voxel responses with a coherent scout term and frequency-dependent noise regularization. The bank is applied to the hidden measurements by the scanner. Absolute gain is preserved. Wrong phase, over-smoothing and noise amplification are measured separately.

## Critical path and interface audit

* The scanner calls the upstream-derived choose_source_target, grid_data, kernel matrix application and complex conjugate_gradient in engine.py. Its CG reconstruction operates on rounded, possibly repeated positions with reference sensitivities. The editable calibration class combines the two upstream calibration responses. The other module turns the inferred shifts and source geometry into the local bank. This CPU adaptation skips the paper's MLP compression and any clinical data dependency.
* The worker and scanner are hash checked. The grader uses a separate process and exact-length numeric payloads, without loading pickled submissions. Only the in-tree calibration interface can drive the scanner. Tests and solution stay outside the build context. No claim of isolation from deliberately malicious root code in a shared container is made.
* Contract review covered object and receiver coordinates, cycles per FOV, echoes in seconds, field phase sign, nuisance intercept, missing pixels, even-index navigator grid, assignment to shots, full scan availability, ties to even, clipping and duplicate noise, no wrapping until Cartesian addressing, fixed CG stops, gradient edges, masks, equal regime weights and inclusive limits. One interface-only smoke passes under the oracle.
* Private audit.py passed in Docker. It cross-checks voxel phase with direct Fourier responses, all readout offsets and indices, batched application with an explicit contraction, normal equations against a dense discrete Fourier matrix with an alias and a duplicate, and cancellation versus overload of repeated taps.

## Measured oracle results

Each headroom percentage is 100 × (ceiling − observed) / ceiling. The second half uses the maximum of the twelve per-regime means on each axis. Results use full precision before display rounding.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|""")
margins=[]
for key,limits in [('pooled',pool),('peak',cap)]:
    for axis,b,x,y in zip(axes,limits,parse('dev-1',key),parse('blind-1',key)):
        m,n=100*(1-x/b),100*(1-y/b)
        margins.extend([m,n])
        say(f'| {key} | {axis} | {b:.3f} | {x:.7f} | {m:.2f}% | {y:.7f} | {n:.2f}% |')
assert min(margins)>=15 and max(margins)<=24
say("""
The remaining gates are binary. Both suites passed fixed-file integrity, process exit and serialization, shape/type and finiteness checks, field and coefficient range checks, and the per-sample gain bound on every scan. Zero violations are allowed. Each run covers 42 field maps with 20 states apiece, 26,880 local kernels, 5 pooled and 60 regime comparisons.

| Docker run | Reward | Verifier seconds | 600 s / runtime | Peak cgroup MiB |
|---|---:|---:|---:|---:|""")
for name in names+controls:
    say(f'| {name} | {reward(name)} | {wall(name):.3f} | {600/wall(name):.2f}× | {peak(name)/2**20:.1f} |')
say("""
Development uses seed root 114235. After pilot calibration, the fresh validation used 202631753 with the same profiles and wholly regenerated inputs. The holdout.log exploratory pilot predates the six-replicate profiles and is excluded. Only the base seed and test directory change for fresh evaluation. The four final runs used fresh containers. All twelve regime rows, pooled and maximum scores agree digit for digit between consecutive runs per suite. No threshold or solver changes followed the fresh validation.

## Control failures

The untouched starter raises at the missing field estimator. The standalone control installs a separate inverse FFT and sensitivity combination program. The scanner never accepts separate images and still reaches the missing estimator. The static control keeps rigid demodulation, nearest-grid assignment and reconstruction, but assumes zero field and uses identity central taps. The strong solver profiles all five echoes on a 0.5 Hz grid, fits a robust fourth-degree spatial surface with local smoothed residual correction and cubic interpolation, then solves position-specific weighted complex ridge problems for the moved coils and inferred field. Regularization depends on noise and radius. It treats clipped taps as single sources.

| Control | Field | Multicoil | Image | Detail | Gain | Reward |
|---|---:|---:|---:|---:|---:|---:|""")
for name in controls:
    entries=['—']*5 if name in controls[:2] else [f'{v:.7f}' for v in parse(name,'pooled')]
    say('| '+name+' | '+' | '.join(entries)+' | '+reward(name)+' |')
strong=controls[-1]
fail=lambda vals,limits:[a for v,b,a in zip(vals,limits,axes) if v>b]
say('\nThe strong baseline misses pooled '+', '.join(fail(parse(strong,'pooled'),pool))+'. The following rows compare against the regime ceilings alone.\n')
say('| Regime | Field | Multicoil | Image | Detail | Gain | Failed |')
say('|---:|---:|---:|---:|---:|---:|---|')
multi=[]
for i in range(12):
    row=parse(strong,'regime '+str(i))[1:]
    bad=fail(row,cap)
    if len(bad)>=2:multi.append(i)
    say(f'| {i} | '+' | '.join(f'{v:.6f}' for v in row)+' | '+(', '.join(bad) or 'None')+' |')
assert len(multi)>=4
say(f'\n{len(multi)} regimes independently violate at least two caps ({", ".join(map(str,multi))}). This is a measured control result. Frontier-agent failure remains untested.')
say('\nA separate ablation kept the oracle field and removed just the coherent scout covariance contribution. Pooled scores in table order were '+', '.join(f'{v:.7f}' for v in parse('ablation','pooled'))+' with reward '+reward('ablation')+'.')
say("""
## Reproduction

Use the private run script with argument build, then batch with arguments dev-1 dev-2 blind-1 blind-2, or use verify with any control name. All manual containers use the requested two-CPU and thread settings, no network, no GPU, a 3 GiB memory and swap limit, automatic removal and explicit cleanup on exit. The final image tag was bmebench-a-bme-288-magneticreso-fast-reconstruction-o:dev. Harbor 0.28.0 parsed task.toml using its own Task class. Measurements are from direct Docker invocations of the task scripts, not a hosted agent trial. The public manifest covers nine files and task.sha256 covers the full task tree.""")
Path('A-REPORT.md').write_text(log.getvalue())
seed=json.loads(Path('seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['multi-echo navigator field inference','rigid trajectory and pose-dependent coil encoding','five-tap multichannel k-space correction','Cartesian sensitivity-encoded complex CG','correlated boundary noise propagation'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(multi))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
