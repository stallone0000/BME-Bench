import json,hashlib
from pathlib import Path
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
def load(k):
 p=Path('final')/k
 x=json.loads((p/'results.json').read_text())
 assert float((p/'reward.txt').read_text())==x['reward']
 x['peak']=int((p/'log').read_text().splitlines()[-1])/2**30
 return x
suites=['blind','dev','pilot','stress']
names=['B','Dev','Stress 147','Stress 148']
runs=[[load(k+str(i)) for i in ([2,3] if k in ['blind','dev'] else [1,2])] for k in suites]
unrestricted=[load(k+'1') for k in suites[:2]]
controls=[load(k) for k in ['nop','bypass','decoupled','classical']]
allr=sum(runs,[])+unrestricted
pool=allr[0]['pooled_ceilings']
worst=allr[0]['worst_case_ceilings']
def regs(r):return [c for c in r['cases'] if 'metrics' in c]
for r in allr+controls:
 assert r['pooled_ceilings']==pool and r['worst_case_ceilings']==worst and r['peak']<3 and len(regs(r))==16
for r in allr:
 assert r['reward']==1 and r['counts']['pass']==31 and r['runtime_sec']<=225
 assert r['cases'][2]['details']['max_abs_diff']==0
 for k,d in [('pooled_metrics',pool),('worst_case_metrics',worst)]:
  for name,val in d.items():
   assert r[k][name]<=.85*val,(k,name,val,r[k][name])
for r,s in runs:
 assert r['pooled_metrics']==s['pooled_metrics']
 assert [(c['id'],c['trajectory_sha256']) for c in regs(r)]==[(c['id'],c['trajectory_sha256']) for c in regs(s)]
assert all(r['reward']==0 for r in controls)
bad=[r for r in regs(controls[-1]) if not r['passed']]
assert len([r for r in bad if len(r['sla_errors'])>=2])>=4
assert all(not r['invariant_errors'] for r in regs(controls[-1]))
def table(headers,rows):
 return '\n'+'| '+' | '.join(headers)+' |\n|'+'---|'*len(headers)+'\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)
def margins(field,ceilings):
 def pair(r,k,v):
  x=r[field][k]
  return f'{x:.5f} ({100*(1-x/v):.1f}%)'
 return table(['Metric','Limit',*names,'Classical on B'],[[k,v,*[pair(r,k,v) for r,s in runs],controls[-1][field][k]] for k,v in ceilings.items()])
def key(c):return c['id'].split('_')[0]
def peak(k):return max(c['invariants'][k] for r in allr for c in regs(r))
def low(k):return min(c['invariants'][k] for r in allr for c in regs(r))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
oracle=allr[0]
for r,s in zip(unrestricted,runs):
 assert r['pooled_metrics']==s[0]['pooled_metrics']
 assert [z['trajectory_sha256'] for z in regs(r)]==[z['trajectory_sha256'] for z in regs(s[0])]

worst_time=max(r['runtime_sec'] for r in allr)
c=oracle['cases'][1]['call_counts']
summary=table(['Suite','Checks twice','Seconds, run 1 / 2','Max RSS GiB','Max cgroup GiB','Identical trajectories'],[[name,'31/31',f"{x['runtime_sec']} / {y['runtime_sec']}",max(x['peak_rss_gib'],y['peak_rss_gib']),f"{max(x['peak'],y['peak']):.3f}",'16/16'] for name,(x,y) in zip(names,runs)])
control_table=table(['Control','Reward','Checks','Regimes failed','Pooled failed','Seconds','RSS GiB','Cgroup GiB'],[[name,r['reward'],f"{r['counts']['pass']}/31",sum(not z['passed'] for z in regs(r)),r['families']['F8_pooled_quantitative_slas']['fail'],r['runtime_sec'],r['peak_rss_gib'],f"{r['peak']:.3f}"] for name,r in zip(['Untouched','Standalone','ML with external inverse dynamics','Classical coupled'],controls)])
fail_table=table(['Regime','Classical per-regime breaches'],[[key(z),', '.join(b.split()[2].split('=')[0] for b in z['sla_errors'])] for z in bad])
evidence=table(['Physical check','Observed bound','Requirement'],[
 ['All keys, shapes, finite float64, grid','pass on all trials','16 arrays, grid error ≤ 1e−6 s'],
 ['Maximum trapezoidal defects',f"{peak('q_trap_err')} / {peak('qd_trap_err')}",'0.005 / 0.1'],
 ['Force and residual force mismatch (N)', f"{peak('grf_disc_n')} / {peak('res_f_disc_n')}",'≤ 2.5 each'],
 ['Moment and residual moment mismatch (Nm)', f"{peak('mom_disc_nm')} / {peak('res_m_disc_nm')}",'≤ 1.2 each'],
 ['Mean COP mismatch (cm)',peak('cop_disc_cm'),'≤ 0.8'],
 ['Minimum knee angle (rad)',low('knee_min_rad'),'≥ −0.05'],
 ['Minimum foot height (m)',low('foot_min_y_m'),'≥ 0'],
 ['Activation range', f"{low('act_min')} to {peak('act_max')}",'0.009 to 1.001'],
 ['JCF / MCF mismatch (N)',f"{peak('jcf_disc_n')} / {peak('mcf_disc_n')}",'≤ 2.5 each'],
 ['Equilibrium RMS (Nm)',peak('musc_eq_stance_rms_nm'),'≤ 8'],
 ['Eroded swing vertical force (N)',peak('swing_ghost_fy_n'),'≤ 35'],
 ['CLI / API max difference',0,'≤ 1e−6'],
 ['Frozen assets and call trace','pass','all mandatory']])
regressions=table(['Case','vGRF (%BW)','COP (cm)','Moment (%BW·ht)','JCF (BW)'],[[key(z),*[z['metrics'][k] for k in ['vgrf_mae_bw','cop_2d_mae_cm','moment_10dof_mae_bwht','jcf_mean_mae_bw']]] for z in regs(oracle)[5:8]])

# Verify the actual Harbor result independently of the Docker wrapper.
def harbor(agent,reward):
    folder=Path('final/jobs')/agent
    stats=json.loads((folder/'result.json').read_text())['stats']
    assert stats['n_completed_trials']==1 and not stats['n_errored_trials']
    assert next(iter(stats['evals'].values()))['metrics'][0]['mean']==reward
    r=json.loads(next(folder.glob('*/verifier/results.json')).read_text())
    assert r['reward']==reward
    return r
h=harbor('oracle',1)
n=harbor('nop',0)
repeat=harbor('oracle_repeat',1)
def fingerprints(r):
    return [z['trajectory_sha256'] for z in regs(r)]
assert fingerprints(oracle)==fingerprints(h)==fingerprints(repeat)
for k,(r,s) in zip(suites,runs):
    assert fingerprints(r)==fingerprints(json.loads((Path(k+'1')/'results.json').read_text()))
    assert r['pooled_metrics']==s['pooled_metrics']
assert h['counts']['pass']==31 and h['peak_rss_gib']<3
times=max(worst_time,h['runtime_sec'],repeat['runtime_sec'])
assert times*4<=900
assert max(x['runtime_sec'] for pair in runs for x in pair)<=120
assert all(x['reward']==1 and x['counts']['pass']==31 for x in [h,repeat])
bounds=[]
for tag,field,ceilings in [('Pooled','pooled_metrics',pool),('Individual','worst_case_metrics',worst)]:
    for metric,cap in ceilings.items():
        high=max(x[field][metric] for x in allr)
        bounds.append((tag,metric,100*(1-high/cap)))
minimum=min(z for _,_,z in bounds)
maximum=max(z for _,_,z in bounds)
assert minimum>=15 and maximum<=24
multi=sum(len(z['sla_errors'])>=2 for z in bad)
seed=json.loads((a/'seed_spec.json').read_text())
assert (t/'solution/solve.sh').read_bytes()==Path('main.sh').read_bytes()
assert 'SMOKE CHECK PASSED' in Path('smoke.log').read_text() and 'PASS all 81' in Path('aliases.log').read_text()
def scores(r):
 return ', '.join(f'{k} {v}' for k,v in r['pooled_metrics'].items() if k in ['cop_2d_mae_cm','moment_10dof_mae_bwht','jcf_mean_mae_bw'])
text=f'''# Role A repair verification for {a.name}

The repaired oracle passed all 31 checks on each of four 16-trial suites twice. Harbor 0.28.0 on the Role B fixtures returned **{h["reward"]}** for the oracle and **{n["reward"]}** for nop. All three Harbor jobs completed without errors. This is offline verification against synthetic walking trajectories. It does not establish accuracy in patients.

## Physical system and repair

The solver installs replacements in the cleaned package and runs its normal CLI and API. The full paper and code mapping is in [PROVENANCE.md](PROVENANCE.md). The four frozen sources and model files match the original verifier hashes. The first B trial recorded {c['foot_opt_calls']} foot optimization, {c['cop_ckpt_loaded']} checkpoint load, {c['mlp_ar_forward_calls']} neural forward calls, {c['rnea_model_inits']} multibody model creation, {c['casadi_nlp_calls']} CasADi solver creation and {c['muscle_model_inits']} muscle model initializations. The verifier traces mandatory components on every trial.

1. Resolve ordinary, study and offset-removed names independently for each landmark, including pelvis, heel and toe landmarks. Refine vertical drift with the upstream PyTorch foot optimizer. Use the signed world-frame treadmill correction for relative velocity and heading. Section 2.1 requires the vector for every treadmill trial. Physics checks also read it directly from the trial input.
2. The neural COP rollout and force tracker share a clearance mask. Weak airborne forces can be rejected. Stronger leakage requires sustained absent COP support, and loaded impacts survive clearance lag. COP interpolation uses supported samples. At the original reg06 failure, node 8, the right vertical load now measures 219 N against 195 N truth, with horizontal COP about (−227, 184) cm against (−226, 183) cm. See repair/smoke.log.
3. Marker Jacobians refine the joint track. Robust mesh fitting of 3D force samples and vertical impulse calibration retain rapid braking. The 23-DOF trapezoidal tracker couples first-order effort, passive MTP mechanics, twelve smooth contact spheres and root residuals. It uses unexpanded CasADi functions and limited-memory IPOPT with 145 iterations and an optional 85-iteration continuation when nonlinear force or residual checks warrant it. A continuation must improve physical fit and preserve foot clearance. This is a bounded estimate. Global optimizer convergence is not assumed.
4. Recompute recursive Newton–Euler dynamics and solve a bounded QP for 18 muscle groups using the fiber force curves. Joint loads and KAM come from the simulated reactions and muscle forces. The independent verifier recomputes forces, COP, moments, equilibrium, JCF and MCF from submitted trajectories and activations.

### Role B regression cases
{regressions}
The two heading cases exercise the two suffixed TRC exports. The additional Docker regression in repair/aliases passed all 81 combinations of the four foot labels and all six duplicate priority orders. Both stress batches also use mixed suffixes within files. No changes were made to B's 16 input or truth sets. Pre-repair hashes of all 16 ground-truth archives are in repair/gt.sha256.

## Calibration and generalization

Six competing axes cover force, COP, posture, moments, dynamic consistency and joint loading. Ten pooled thresholds and seven existing per-regime thresholds tightened. Pooled peak MCF stayed at 0.330 BW. The two added per-regime peak limits protect individual KAM and MCF impacts. The physical tolerances and all 31 checks remain in force. The verifier also enforces float64 output and rejects nonfinite changes in the CLI repeat. Five-decimal rounding occurs on each trial metric for pooling and again on the mean. Individual ceilings use unrounded metrics. The tables show recorded values with percentage headroom, computed as 100 × (1 − value / ceiling).

Across the four suites, the most demanding observed value for each of the 20 limits has **{minimum:.2f}% to {maximum:.2f}%** headroom. Every suite clears every limit by at least 15%. Individual suites differ. Some nonlimiting cells exceed 28%, including B's pooled vertical force and kinematics. The binding B checks include pooled ten-moment error and the individual COP, KAM and peak MCF limits. The two tables expose the full distribution. The classical column is in metric units.

### Pooled means
{margins('pooled_metrics',pool)}
### Largest individual errors
{margins('worst_case_metrics',worst)}
### Physical and discrete requirements

The extrema below cover 64 distinct trials and their repeats. Diagnostics in the JSON files are rounded to six decimal places, so displayed zeros include values below display precision.
{evidence}

## Docker and Harbor verification

The Linux ARM64 image ran as UID 0 and was built with the authorized base using the single dev tag bmebench-a-{a.name}:dev. The runner starts a fresh offline container with --rm, two CPUs, 3 GiB of memory and no extra swap. It applies the specified installation script then invokes /tests/test.sh. A spawned worker evaluates alternating trials while the parent handles the others. Scores are reduced in manifest order. Serial testing under host contention ranged from 150.49 to 184.36 s in two four-way batches. Each final trajectory digest also matches the earlier serial result. Digest comparison covers the raw bytes of every float64 array in every trial. The CLI repeat and API agree exactly.
{summary}
The table reports two consecutive direct Docker runs on the performance cores with a two-CPU quota. These eight runs range from {min(x["runtime_sec"] for pair in runs for x in pair):.2f} to {max(x["runtime_sec"] for pair in runs for x in pair):.2f} seconds. The earlier unrestricted runs under concurrent load took {unrestricted[0]['runtime_sec']} s on B and {unrestricted[1]['runtime_sec']} s on Dev. Both scored 31/31 and matched the same trajectory hashes. Harbor verified B twice with default scheduling in {h['runtime_sec']} and {repeat['runtime_sec']} s, with at most {max(h['peak_rss_gib'],repeat['peak_rss_gib'])} GiB peak RSS. Nop passed {n['counts']['pass']}/31 in {n['runtime_sec']} s. The Docker runner sets CPU affinity to 5–9 and 15–19 for these paired timing runs. The four controls used unrestricted placement. The 120 s runtime target is sensitive to host contention. The 900 s verifier budget gives {900/times:.2f}× the slowest final oracle time. Peak container memory is measured directly via memory.peak in Docker. Process RSS is the maximum reported across the verifier and children.

B uses the unchanged independent hidden trials, Dev uses the original A trajectories, and Stress 147 and 148 use fresh seeds 20261230147 and 20261230148. Both vary anthropometry, speed, world frame, marker exports and measurement noise. The independent stress data informed ceiling calibration. The solver reads only trial inputs, package code and model assets. It never branches on trial identifiers, scores or seeds.

An exploratory generation for 147 produced a 4.245 BW impact with a flight gap in the high-KAM walking regime. An early solver failed on that pilot. The raw pilot and its score remain in repair/fresh and repair/experiments/v3f. For both stress batches, the truth generator requires each foot's peak vertical force to lie strictly between 0.65 and 1.8 BW. On a violation it restores nominal anthropometry and speed for that regime and solves again with the same heading, pathology and observation seed. This affected 147 R12 and 148 R07 and R09. No regimes were dropped. This rule applies only to new phantom generation and never to candidate output, Dev or B.

## Wrong controls

The four scripts are in a-controls. The untouched workspace fails the entry path. Standalone omits the required biomechanical stages. The ML-augmented inverse dynamics control uses the repaired front end and muscle solver with external loads and no coupled tracking. Bypass and decoupled fail the required call trace. Their uninstrumented follow-up trials in the earlier serial check also failed all 16 regimes. Missing metrics count as failed checks. The private check_control.py comparison verifies all five installed comparator modules against b-controls/run_controls.py. The classical control reproduces B's full four-stage quadratic tracking and bounded muscle solver, including units, suffixes, treadmill and heading corrections. It passes all physical invariants and fails {len(bad)} regimes, including {multi} with multiple breaches. It also misses {controls[-1]['families']['F8_pooled_quantitative_slas']['fail']} pooled requirements. Three discriminating means were {scores(controls[-1])}.
{control_table}
{fail_table}

## Reproduction and integrity

Run from repair after building the image. For B and Dev the initial runs used default placement. The two performance-core repeats use ./run final/blind2 /sol_ro/solve.sh hidden and ./run final/dev2 /sol_ro/solve.sh dev, then the same commands with suffix 3. The fresh inputs can be generated with ./generate pilot_checked 20261230147 and ./generate stress 20261230148. Run ./pair final/pilot pilot_checked and ./pair final/stress stress. Each control uses ./run final/NAME /controls/SCRIPT.sh. Harbor jobs used ./harbor_run nop, ./harbor_run oracle and ./harbor_run oracle oracle_repeat. Results and logs are in repair/final/jobs. Each Docker verification directory under repair/final contains results.json, reward.txt and log. Run python3 audit.py while the image exists to reproduce [PUBLIC-HANDOFF.md](PUBLIC-HANDOFF.md). All public files and archive members were scanned for provenance and private identifiers.

* Solver SHA-256 `{digest(t/'solution/solve.sh')}`
* Verifier SHA-256 `{digest(t/'tests/evaluate_hidden.py')}`
* Public manifest SHA-256 `{digest(a/'PUBLIC-HANDOFF.md')}`
'''
(a/'A-REPORT.md').write_text(text)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
 real_system_mechanisms=['Foot-floor drift optimization with PyTorch L-BFGS','Autoregressive neural COP estimation with the original checkpoint','23-DOF recursive Newton–Euler inverse dynamics and 12-sphere compliant contact','CasADi and IPOPT collocation with first-order actuation and passive MTP mechanics','18-group Hill muscle recruitment and compressive joint and medial knee loading'],
 wrong_controls_failed=4,strong_baseline_failed_regimes=len(bad),strong_baseline_multi_axis_failed_regimes=multi,
 harbor_oracle_reward=h['reward'],harbor_nop_reward=n['reward'],oracle_verify_sec=repeat['runtime_sec'],harbor_oracle_verifier_seconds=[h['runtime_sec'],repeat['runtime_sec']],total_hidden_cases=31,
 minimum_headroom_percent=round(minimum,4),tested_suites=4,repeats_per_suite=2,slowest_verifier_sec=times,timeout_factor=round(900/times,2))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(summary,control_table,minimum,maximum)
