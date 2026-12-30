from results import *
from datetime import datetime
import hashlib
a=root.parent
t=a.parents[1]/'tasks'/a.name
out=[]
def add(s):out.append(s)
add("""# Arterial wall calibration and transfer repair

## Failure and repair

The frozen counterexample is a compliant wall at seed 813533. A separate replay using the submitted forward solver for calibration synthesis reproduced K = 6 kPa and cost 0.48858144. The repaired fit gives K = 8.999979 kPa and cost 3.0941e−8 before mesh compensation. Both fits select coupling 0 and exclude rows 2, 3, 6 and 9. See gate121/trace.log. The scored runs below use independent reference synthesis.

The joint fit now allows 450 function evaluations. Above the noise floor it retries the volumetric triple from interior compliant and stiff starts, keeping the lowest cost and preserving the fitted gauge coordinates, optical drift and clock as starting values. The two mesh sweeps produce six normalized residual blocks. The transfer objective gives the porosity and pressure fields more influence in its weighted mean and uses a 24th-power penalty for large individual errors. A second coarse sweep corrects the tangent model before the final solve. All specimens use the same algorithm without family, seed or specimen identifiers. The repair only changes solution/fit.py in the task. The seven frozen verifier hashes and all public files are unchanged.

## Physical execution

The bridge constructs a vessel, two-point profiles, nonlinear deviatoric and volumetric skeleton and strain-dependent filtration. The solver assembles the supplied moving-domain weak balance and three global constraints. It differentiates local displacement contributions and the global flow and radius columns, then backtracks to maintain orientation. Calibration screens both coupling modes, ranks frame exclusions after projecting out gauge sensitivities and estimates a shared quadratic phase clock jointly with loads and material. A single effective vector predicts every validation load.

The grader hashes the fixed build inputs and compiles an independent reference implementation. Identification exits before a new process solves the production sweep. The trusted audit reassembles every state, checks closure, orientation, signed flow, pressure drops, volume, fluid bounds, solid area and midpoint pressure, and reconstructs all six observables. Matching uses fractional wall depth and groups two fine elements per coarse cell. A standalone material estimator cannot supply those states through the unmodified starter. PROVENANCE.md gives the equation and file mapping.

The contract fixes zero-based acquisition time, simultaneous readings, missing cells, gauge clipping, no padding or lag, repeated gauge values, reference radii, units, pressure sign and bath origin, point weights, comparison load, depth matching, denominator floor, inclusive limits and equal specimen weights. The only public smoke has two frames. The task is a steady synthetic mechanics experiment with no clinical inference.

## Verification

Each suite has twelve specimens across six wall and transport families with both coupling modes. The frozen suite uses 813527–813538. An initial stress run using 967143–967154 informed the fluid weighting. The final independent suite changes the RNG seeds to 20261230–20261241 in the container copy only. It redraws load jitter and scale, shuffled acquisitions where applicable, clock amplitudes and phases, noise, disturbances and missing cells. Physical designs and deterministic protocol choices remain fixed. This checks acquisition generalization within the same physical regimes.

Each statistic is computed after normalizing against the uncorrected mesh discrepancy. Margin equals 100 × (1 − statistic / ceiling). Maxima implement the individual lock. Comparisons precede display rounding.

| Axis | Statistic | Ceiling | Frozen | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|""")
d,f=[read(root/key) for key in ('dev1','fresh1')]
for key,x in [('dev2',d),('fresh2',f)]:
    assert read(root/key)['cases']==x['cases']
for k,name in enumerate(d['cases'][-1]['scores']):
    for j,stat in enumerate(['Mean','Maximum']):
        b=limits[j][k]
        line=f'| {name} | {stat} | {b} |'
        for x in [d,f]:
            v=axes(x)[j][k]
            margin=100*(1-v/b)
            assert 18<=margin<=24,(name,stat,margin)
            line+=f' {v:.9f} | {margin:.2f}% |'
        add(line)
add('\nFrozen specimen 6 scores in table order are '+', '.join(f'{v:.8f}' for v in summary(d)[6])+'.')
add("""
## Runs and controls

All checks are mandatory. Each run includes the build, twelve specimens and a single cohort check covering six means. Discrete checks are pass or fail. Both oracle repetitions match exactly on every case record in each suite. Seconds below use the internal verifier clock. Memory is sampled cgroup non-file usage and can miss short peaks. Direct Docker runs also impose a 3 GiB hard limit, two CPUs, no network and automatic removal. No GPU is used.

| Run | Passed | Failed | Failed specimens | Failed families | Reward | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|""")
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','reviewer_strong']
def row(key,path,expected):
    x=read(path)
    c=x['counts']
    failed=[r for r in x['cases'][1:13] if not r['pass']]
    reward=float((path/'verifier/reward.txt').read_text())
    assert reward==expected and c['total']==14
    add(f"| {key} | {c['pass']} | {c['fail']} | {len(failed)} | {len(set(r['family'] for r in failed))} | {reward} | {x['seconds']:.3f} | {x['peak_nonfile_bytes']/2**20:.2f} |")
    if expected: assert x['seconds']<=120
    return x
for name in ['dev1','dev2','fresh1','fresh2']+controls:row(name,root/name,int(name not in controls))
for agent in ['oracle','nop']:
    p=next((root/'native'/(a.name+'-'+agent)).glob('*/verifier')).parent
    x=row('Harbor '+agent,p,int(agent=='oracle'))
    result=json.loads((p/'result.json').read_text())
    assert result['exception_info'] is None and result['reward_valid']
    if agent=='oracle':
        assert x['cases']==d['cases']
        v=result['verifier']
        end,start=[datetime.fromisoformat(v[key].replace('Z','+00:00')) for key in ('finished_at','started_at')]
        duration=(end-start).total_seconds()
add(f"""
Native Harbor ran the oracle and starter without exceptions. The native oracle verifier took {duration:.3f} s including overhead, giving {600/duration:.2f}× against the 600 s allowance.

The starter lacks equilibrium. The standalone bypass estimates thin-wall compliance and Darcy flow without repairing equilibrium. The decoupled solver fits optical measurements with nominal transport and pre-stretch. The earlier strong baseline jointly fits loads, material and constant-frequency interference. The more complete reviewer_strong control is the reviewer’s independent bounded fit with quadratic phase search, joint refinement and two regularized Gauss–Newton corrections using all six fields. It is the primary strong control for the status count.

| Reviewer specimen | Failed limits |
|---|---|""")
strong=read(root/'reviewer_strong')
bad=[r for r in strong['cases'][1:13] if not r['pass']]
assert sum(len(r['failed'])>=2 for r in bad)>=4
for r in bad+[strong['cases'][-1]]:add(f"| {r['id']} | {', '.join(r['failed'])} |")
add("""
## Evidence

Raw Docker records live in gate121/<run>/verifier and native jobs in gate121/native. Build the environment with the prescribed dev tag. From this directory run bash gate121/check.sh with each direct run name above after moving existing logs aside. Use bash gate121/native.sh with oracle or nop in a fresh jobs directory. The public scan and hashes are in PUBLIC-HANDOFF.md. The private license stays with the solution.
""")
add('Oracle fit SHA-256 is `'+hashlib.sha256((t/'solution/fit.py').read_bytes()).hexdigest()+'`.')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=json.loads((a/'A-STATUS.json').read_text())
status.update(status='ready_for_b',wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(bad))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
