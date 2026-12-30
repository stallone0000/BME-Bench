"""Render the handoff from this task's Docker and Harbor verification records."""
import json
import re
from pathlib import Path

base = Path(__file__).resolve().parent
results = base / 'results/repair'
seed = json.loads((base/'seed_spec.json').read_text())
task = base.parents[1] / 'tasks' / seed['task_id']
verifier = (task/'tests/run_verifier.py').read_text()
axes = ['cold','hot','motion','distal']
def limits(prefix):
    return {axis: float(re.search(rf'^{prefix}_LIMIT_{axis.upper()} = ([\d.]+)$',
                                  verifier,re.M)[1]) for axis in axes}

pool, local = limits('MEAN'), limits('CASE')
contract = (task/'environment/CONTRACT.md').read_text()
for axis in axes:
    row, = [line for line in contract.splitlines() if line.startswith('| '+axis.title()+' |')]
    assert [float(value) for value in row.split('|')[-3:-1]] == [pool[axis], local[axis]]
oracles = ['dev1','dev2','fresh1','fresh2','holdout1','holdout2','post1','post2']
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
blind = ['b-nop','b-standalone_bypass','b-decoupled_static','b-strong_relax_round',
         'b-strong_kin_gate_range_joint','b-strong_mean_beam_joint','b-strong_10restart_cd_lbfgs']
runs = oracles + controls + blind
reports = {r: json.loads((results/f'{r}.json').read_text()) for r in runs}
def records(run):
    return [c for c in reports[run]['cases'] if 'metrics' in c]
def metrics(run):
    return [c['metrics'] for c in records(run)]
def misses(c):
    return [a for a in axes if c['metrics'][a] > local[a]]
def failed_families(run):
    return {c['family'] for c in records(run) if len(misses(c)) >= 2}
def resources(run):
    log = (results/f'{run}.log').read_text()
    reward = float(re.search(r'^reward ([\d.]+)',log,re.M)[1])
    m,s = re.search(r'real\s+(\d+)m([\d.]+)s',log).groups()
    peak = int(re.search(r'^peak (\d+)',log,re.M)[1])/2**20
    return reward,60*int(m)+float(s),peak
for run in runs:
    reward,wall,peak = resources(run)
    counts = reports[run]['counts']
    assert counts['total']==28 and peak<=3072
    assert reward == float(counts['pass']==28) == float(run in oracles)
    if run in oracles:
        assert wall<=120 and len(metrics(run))==12
        assert all(15<=h<=24 for h in reports[run]['summary']['headroom_pct'].values())
for prefix in ['dev','fresh','holdout','post']:
    assert metrics(prefix+'1') == metrics(prefix+'2')
    assert [c['errors'] for c in records(prefix+'1')] == [c['errors'] for c in records(prefix+'2')]
for r in oracles:
    prior = json.loads((results/'before-final-calibration'/f'{r}.json').read_text())
    assert prior['counts']['pass']==28 and [c['metrics'] for c in prior['cases'] if 'metrics' in c]==metrics(r)
for run in [controls[-1],blind[-1]]:
    assert len(failed_families(run))>=4
    assert sum(reports[run]['summary']['mean_'+a]>pool[a] for a in axes)>=2

for r in ('dev1', 'fresh1'):
    prior = json.loads((results/'before-local-calibration'/f'{r}.json').read_text())
    assert prior['counts']['pass']==28
    post = json.loads((results/'before-motion-refinement'/f'{r}.json').read_text())
    assert [c['metrics'] for c in post['cases'] if 'metrics' in c]==[c['metrics'] for c in prior['cases'] if 'metrics' in c]

lines = []
write = lines.append
def table(names, rows):
    write('| '+' | '.join(names)+' |')
    write('|'+' --- |'*len(names))
    for row in rows:
        write('| '+' | '.join(map(str,row))+' |')
    write('')

write("""# Role A repair and verification

## Boundary repair

The entrance path was indexed by a signed displacement offset. It could wrap at the left boundary and access column 41 even for an exact sample at the right boundary. The oracle and the Role A numerical controls now use the same bounded lookup. They evaluate the CT at the nearest endpoint outside the field and retain the displaced world x for the lateral profile. No changes were made to the reference transport, case generator, verification tolerances or safety checks.

The private edge regression in development/check_edges.py uses unequal end columns, two off-axis beams, fixed and moving sites, exact endpoints, fractional shifts and excursions beyond each end. The largest absolute error was 3.55 × 10⁻¹⁴ Gy. In disposable containers audit.sh checks that removing the upper bound throws an index error, removing the lower bound corrupts six values, dropping the volume correction corrupts 48 values and omitting range latency shifts starts by up to 500 ms. See results/repair/edges.log.

## System and optimizer

PROVENANCE.md maps the paper and source commit. In a disposable ARM64 container, running extract.py from the read-only checkout reproduced all four Python modules and beam.dat byte for byte. The depth integral and Gaussian width derive from the upstream 170 MeV simulation. The retained Point objects carry switch-dependent exposure times. The solver samples displacement at three times in each dwell, converts HU to stopping power, accumulates fixed and moving water depths and applies the volume correction through the upstream beam kernel. The worker sums the chosen columns and calls the ported radiation criterion. The verifier perturbs both calibrations and rescales optimizer inputs, replays each selected plan and compares every candidate column to its own binary64 implementation.

The 12 acceptance cases form six pairs. They vary the sign of the wedge, latency and respiratory phase, curved distal geometry and tissue heterogeneity, cough and drift, long dwell and couch offsets, and combinations of these factors. Each case has 63 reservations, five gates, seven ranges, 378 monitored voxels and five or six traces. One common schedule selects among 35 alternatives per slot.

The optimizer initializes multiple schedules by minimizing a quadratic approximation and refitting nonnegative fluences. It projects proposed column swaps against the remaining active set, verifies gains by exact refits and polishes the bounded weights with analytic gradients. A second exchange search uses the full dose objective. Tight plans can receive two more groups of five starts. The first changes the tradeoff between target and distal errors. The second places more weight on variation across traces. If the largest scaled error remains high, the last exchange search uses a higher power of the squared losses to emphasize large errors and uses more of the available peak-dose allowance. Candidate selection compares the worst scaled error. Internal optimization scales are distinct from the verifier limits.

## Calibration and reproducibility

The independent verifier had replaced the earlier development harness. The current validation.sh runs its 28 checks for every candidate. Dev uses the 12 original seeds. Fresh adds 2,000,003 to each acceptance seed in a temporary container copy. Holdout adds 3,000,017. This redraws motion timing, perturbations, ranges and gate assignments within the same physical families. Edge fixtures are unchanged.

Pooled motion tightened from 0.089 to 0.072 Gy because the corrected transport alone left 36.6% slack on the independent suite. After improving the solver, both dev and fresh passed all 28 checks under the original case ceilings. The original dev worst margins were 15.3% cold, 14.5% hot, 29.5% motion and 11.6% distal. To center the local margins, hot changed from 0.060 to 0.062 Gy, motion from 0.100 to 0.092 Gy and distal from 5.10 to 5.35 Gy. Cold and all absolute dose and coverage safeguards stayed fixed. The contract and verifier agree. The runs in results/repair/before-local-calibration and before-motion-refinement show identical per-case measurements for the same solver on each side of that calibration.

An extra holdout generated after calibration passed twice but exposed only 11.92% pooled motion headroom. This motivated the second group of starts and the higher-power refinement. Holdout became a stress regression after this refinement. The fourth suite (post1 and post2, labeled Unseen) adds 4,000,037 to every acceptance seed and was first generated after freezing the solver. All suites use the independent verifier and its case generator. The optimizer has a fixed RNG seed of 777 and receives no case seed or case identifier.

The frozen solver passed all four suites before final calibration. The holdout pooled motion margin was 14.96% and its worst motion margin was 24.35%. The unseen worst distal margin was 14.63%. The final mean motion ceiling is 0.073 Gy and the local motion and distal ceilings are 0.091 and 5.40 Gy. These calibration decisions used the observed margins. The fourth suite therefore tests solver generalization and also contributed to local threshold calibration. No case was removed. The before-final-calibration directory preserves the original measurements. All 28 checks ran again in each final run below.

Build with bash build.sh. For each run below use bash validation.sh followed by the run name. Use bash harbor-check.sh to run both native Harbor agents. Each direct Docker run uses a fresh network-disabled, two-CPU Docker container with a 3 GiB memory limit and no GPU. Times cover the full verifier, including worker launches and reference replay. Memory is the cgroup peak, including file cache. The per-case metrics and maximum errors agree across both runs of each suite. A separate verifier check repeats a full worker invocation and compares every output.
""")
table(['Run','Reward','Checks passed','Seconds','Peak MiB','Timeout ratio'],
      [[r,v,f"{reports[r]['counts']['pass']}/28",f'{w:.3f}',f'{m:.1f}',f'{600/w:.2f}×']
       for r in oracles for v,w,m in [resources(r)]])
write('## Dose margins\n')
write('The pooled value averages the twelve case RMS values. The worst value is the maximum case RMS. Headroom is 100 × (1 − value / ceiling). Floors reverse the sign. Dose units are Gy.\n')
suites = ['dev1','fresh1','holdout1','post1']
rows=[]
for name,lim in [('Mean',pool),('Worst',local)]:
    for axis in axes:
        row=[name,axis,lim[axis]]
        for r in suites:
            x=reports[r]['summary']['mean_'+axis] if name=='Mean' else max(m[axis] for m in metrics(r))
            h=100*(1-x/lim[axis])
            assert 15 <= h <= 24, (name,axis,r,h)
            row += [f'{x:.6f}',f'{h:.2f}%']
        rows.append(row)
table(['Lock','Axis','Limit','Dev','Margin','Fresh','Margin','Holdout','Margin','Unseen','Margin'],rows)
write('The absolute safeguards below apply separately to every scenario. They are reported at the most restrictive observed value.\n')
rows=[]
for key,lim in [('max_target',12),('max_entrance',12),('max_distal',9.2),('min_d95',7.8),('min_v95',70)]:
    floor=key.startswith('min')
    row=[key,('≥ ' if floor else '≤ ')+str(lim)]
    for r in suites:
        x=(min if floor else max)(m[key] for m in metrics(r))
        h=(1-x/lim)*(-100 if floor else 100)
        row += [f'{x:.4f}',f'{h:.2f}%']
    rows.append(row)
table(['Safeguard','Limit','Dev','Margin','Fresh','Margin','Holdout','Margin','Unseen','Margin'],rows)
write('Every oracle run has 756 legal slot choices across 12 cases, zero out-of-range fluences, zero integration failures and zero failed edge audits. Discrete constraints have no tolerance.\n')
table(['Worker check','Tolerance','Dev max','Fresh max','Holdout max','Unseen max'],
      [[k,limit]+[f"{max(c['errors'][k] for c in records(r)):.4g}" for r in suites]
       for k,limit in [('coords',1e-9),('beams',2e-7),('dose',2e-6),('report',1e-8)]])

write('## Control outcomes\n')
write('The four Role A controls use the untouched starter, a separate working directory with its own planner, nominal-only optimization and a full multi-scenario numerical baseline. The last two use the corrected transport. The strongest control uses ten deterministic starts, up to 22 coordinate sweeps with exact slot minimization and global nonnegative least-squares refits, then bounded analytic-gradient L-BFGS-B optimization on all four criteria and peak penalties. The independent Role B implementations are marked b-. Both nop rows exercise the same untouched workspace.\n')
rows=[]
for r in controls+blind:
    s=reports[r]['summary']
    reward,wall,peak=resources(r)
    failed=[a for a in axes if s.get('mean_'+a,0)>pool[a]]
    cause=', '.join(failed) or 'starter methods unchanged'
    if r=='b-standalone_bypass':
        cause='kernel bypass and '+cause
    if r=='b-decoupled_static':
        cause='transport errors and '+cause
    rows.append([r,reward,f"{reports[r]['counts']['pass']}/28",
                 f"{sum(c['passed'] for c in records(r))}/12",
                 *[f"{s['mean_'+a]:.5f}" if 'mean_'+a in s else '—' for a in axes],
                 cause,f'{wall:.2f}',f'{peak:.1f}'])
table(['Control','Reward','Checks passed','Cases passed',*axes,'Reason for failure','Seconds','Peak MiB'],rows)
write('The Role A strong baseline passed all integrity, calibration, read-only, determinism and edge checks. Each row below lists the local RMS failures alone. Coverage and peak failures are recorded separately in the JSON logs.\n')
table(['Case',*axes,'Missed local axes'],
      [[c['name'],*[f"{c['metrics'][k]:.6f}" for k in axes],', '.join(misses(c)) or 'none']
       for c in records(controls[-1])])
write('## Harbor 0.28.0\n')
rows=[]
for agent in ('oracle','nop'):
    job=(results/f'harbor-{agent}.yaml').read_text().splitlines()[0].split()[1]
    trial,=(base.parents[1]/'synth/a-repair-jobs'/job).glob('*/result.json')
    data=json.loads(trial.read_text())
    vr=json.loads((trial.parent/'verifier/results.json').read_text())
    assert data['exception_info'] is None
    reward=data['verifier_result']['rewards']['reward']
    assert reward==float(agent=='oracle')
    if agent=='oracle':
        assert [c['metrics'] for c in vr['cases'] if 'metrics' in c]==metrics('dev1')
    rows.append([job,reward,f"{vr['counts']['pass']}/28",vr['summary']['elapsed_sec'],vr['summary']['max_rss_mib']])
table(['Job in synth/a-repair-jobs','Reward','Passed','Verifier seconds','Worker RSS MiB'],rows)
write('The public digest and anonymity check is in PUBLIC-HANDOFF.md. The measured baselines establish discrimination for these implementations. No live frontier-agent trial was run. This benchmark evaluates simulated phantoms only.')
(base/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status = dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],
              stack=seed['stack'],gpu_required=seed['needs_gpu'],repo_url=seed['repo_url'],
              commit_sha=seed['head_sha'],real_system_mechanisms=[
                  'Timed stationary-beam delivery with range latency and respiratory motion',
                  'CT stopping power, water depth, volume correction and material-frame dose',
                  'Joint pulse and bounded fluence optimization across breathing scenarios'],
              wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failed_families(controls[-1])),
              strong_baseline_failed_cases=sum(len(misses(c))>=2 for c in records(controls[-1])),
              independent_wrong_controls_failed=len(blind),harbor_oracle_reward=1.0,harbor_nop_reward=0.0)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
