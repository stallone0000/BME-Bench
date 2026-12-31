from validate_r2 import *
import subprocess
p=validate()
subprocess.run(['python3',a/'check-replay-r2.py'],check=True)
subprocess.run(['python3',a/'audit.py'],check=True)
fresh=int((a/'fresh-r2.seed').read_text())
dev=2026123102
for label in ['fresh','fresh-repeat']:
    d=results/(label+'-tests')
    for path in (t/'tests').iterdir():
        assert (d/path.name).read_text()==path.read_text().replace('seed='+str(dev),'seed='+str(fresh))
runtime=min(600/max(map(wall,runs)),480/max(get(k)['subprocess_elapsed_sec'] for k in runs))
status={
 'status':'ready_for_b','round':2,'task_id':a.name,'subdomain':'T01_BSP','stack':'neuro-signal','gpu_required':True,
 'repo_url':'https://github.com/ttlabtuat/singlem','commit_sha':'6db5b5af95f12b6180ffa762723a71ef06c92a4b',
 'real_system_mechanisms':['offline single-channel EEG with unmarked offset runs and drifting interleaved lane calibration','single sparse wire packet under slot, decoded amplitude and encoder view budgets','worst polarity at each staggered frozen CNN and attention client','six pooled and six sets of regime-specific quality constraints'],
 'wrong_controls_failed':len(controls),'strong_baseline_failed_regimes':len(failures(controls[1])),
 'oracle_checks_passed':66,'repeatable':True,'dev_seeds':[dev],'fresh_seeds':[fresh],
 'oracle_runs':{k:reward(k) for k in runs},'control_rewards':{k:reward(k) for k in controls},
 'r1_replay_reward':reward('replay'),'decoded_edge_peak_uv':float((results/'probe.log').read_text().split()[-1]),'headroom_pct':[round(min(p),3),round(max(p),3)],
 'runtime_headroom':round(runtime,3),'packet_sha256':{k:get(k)['packet_sha256'] for k in runs}}
assert (results/'smoke.log').read_text().count('Interface OK')==1
assert '3271729 floats 219 state entries' in (results/'smoke.log').read_text()
lines=[]
write=lines.append
write(f"""# Role A verification, Round 2

The frozen task passed all 66 checks on each of four runs. Across both cohorts the 84 quality comparisons left {min(p):.2f}% to {max(p):.2f}% margin, calculated as 100 × (1 − value / ceiling). The smaller of the wall and candidate time ratios was {runtime:.2f}×. All five negative controls scored 0.0.

## System and rationale

An offline 128 Hz single-electrode EEG must survive a telemetry path with two unmarked faults. The digital register offset precedes interleaved gain mismatch. A calibration reload can occur during a run. The gain error moves low-frequency EEG into the upper band, contaminating the very evidence used to infer offset edges. Twelve simulated recording conditions span six regimes with differing nuisance prevalence, duration and persistence. Conditioned spikes, movement, contact events and muscle activity are genuine target content. Scoring uses the latent pre-fault trace in a separate parent process.

Both staggered receiver grids may use either electrode polarity. The per-trace maximum over signs is taken independently for each offset. Simply negating features is invalid for this nonlinear extractor. Four possible analyses compete with waveform, fast-band, slow-band and worst 250 ms residuals for one 164-slot packet and a shared allowance of 448 forward views per row per call. All six pooled limits are strictly below the RMS of the matching six regime limits. The 42 inequalities are simultaneous. Quality is measured on 384 records per seed, including 64 per regime. Public smoke remains one tone.

The upstream model through line 322 differs only in an anonymized docstring. The private checkpoint verification in results/r2/smoke.log reproduced 219 entries and 3,271,729 floats. See PROVENANCE.md for the revision, checkpoint and paper mapping. The acquisition faults, sign choices, packet and SLOs are benchmark extensions. No patient data, diagnostic validation or streaming claim is implied.

## Mechanical replay and controls

The archived trial contained a rollout with source listings and edits but no final workspace digest. recover-r1.py uses the adapter listing from command 22, the logged receiver diff and subsequent source edits. The intermediate byte sizes and line count match the transcript. check-replay-r2.py matched all 42 reported quality values exactly on the archived verifier with 66/66 checks and reward 1.0. The same unmodified model.py and adapter.py in a-controls/r1_winner were copied into the Round 2 image. See results/r2/replay-check.log and the JSON records.

| Run | Reward | Checks | Failed regimes | W | H | L | T | R0 | R48 | Max views/row |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for label in ['dev','fresh']+controls:
    d=get(label)
    summary=d.get('metrics_summary',{}).get('all')
    cols=[f"{v:.5f}" for v in summary.values()] if summary else ['—']*6
    views=max((c['metrics']['views_per_row'] for c in d['cases'] if c['name'].startswith('hooks_and_budget_')),default='—')
    write('| '+' | '.join(map(str,[label,reward(label),f"{d['counts']['pass']}/{d['counts']['total']}",len(failures(label)) if summary else '—',*cols,views]))+' |')
write(f"""
* The recovered winner passes the CUDA, receiver, permutation, payload, decoded amplitude and resource checks. Its multiple-support search still assumes the observed high band reflects isolated register edges and only fits the original orientation.
* The strong baseline shares the reference fault inference. It protects 95 low modes, fills 69 by magnitude and optimizes both signs and grids using a restricted feature Jacobian, curvature initialization, 110 BFGS steps and all four physical costs. It uses the full view budget and fails five regimes, passing only sleep. Its pooled slow-band error is lower than the reference, at the cost of excess waveform and feature errors.
* The decoupled control shares fault inference and uses the previous reference sparse inverse downdates and 205 BFGS steps for both grids with fixed polarity. It passes all six pooled checks but misses R0 for rhythms and both R0 and R48 for fast activity. This directly demonstrates the value of the regime limits.
* The bypass shares fault inference and uses magnitude-optimal real-valued support followed by quantization. It implements the differentiable probe but bypasses receiver calls during packing.
* The starter stops at its unimplemented receiver. It is the only control missing quality results.

## Reference and reproducibility

The reference compares page states under robust mirror-band regression and rechecks ambiguous rows with alternate passbands and interval fits. It differentiates the supplied frozen model at both orientations, compensates for removed coefficients using the joint local metric and refines retained amplitudes on the nonlinear loss with a restricted curvature estimate. Each call uses 392 views per row. The final rounding and scaling guard checks the true float64 decode. In a separate CPU acquisition diagnostic, the final estimator recovered 19,968 pre-fault traces over 52 development draws within 0.000005 µV before compression. An earlier two-band version missed one run in seed 918. See frontcheck*.log. The separate final Docker probe recovered both scored inputs within 0.000004 µV and exercised full-scale signals, including saturation. It measured a maximum of 164 slots and {status['decoded_edge_peak_uv']:.6f} µV decoded. See results/r2/probe.log.

| Run | Candidate seconds / 480 | Verifier wall seconds / 600 | RSS MiB | Reserved MiB | Packet SHA-256 |
|---|---:|---:|---:|---:|---|""")
for label in runs:
    d=get(label)
    write(f"| {label} | {d['subprocess_elapsed_sec']:.3f} | {wall(label)} | {d['ru_maxrss_kib']/1024:.1f} | {d['cuda_max_reserved_bytes']/2**20:.1f} | {d['packet_sha256']} |")
write(f"""
The digest covers the two ordered quality packet arrays. The slowest candidate took {max(get(k)['subprocess_elapsed_sec'] for k in runs):.3f} s against 480 s. The longest full verifier took {max(map(wall,runs))} s against 600 s, including interpreter startup. Repeats matched every code digest and all scores. Development seed {dev} and validation seed {fresh} use identical code except the generator seed. The receiver and packet interfaces are unchanged from the archived release. The independent scoring implementation builds on the previous blind verifier, with a new nuisance process, sign-wise scoring, limits and packet digests.

## Quality results

Cells give development value / validation value / limit, followed by the two headroom percentages.

| Scope | W | H | L | T | R0 | R48 |
|---|---:|---:|---:|---:|---:|---:|""")
for k,lim in limits().items():
    cols=[]
    for name,v in lim.items():
        x,y=(get(label)['metrics_summary'][k][name] for label in ['dev','fresh'])
        cols.append(f'{x:.5f} / {y:.5f} / {v:.5f} ({100*(1-x/v):.2f}%, {100*(1-y/v):.2f}%)')
    write('| '+k+' | '+' | '.join(cols)+' |')
write("""
## Calibration and scope

The fixed limits were chosen before drawing the fresh seed. Development calibration also used an auxiliary draw (87180862) to check sensitivity to acquisition and EEG differences. On that exploratory draw the final optimizer with the final limits would leave 26.3% and 25.7% on the evoked and state-switch slow-band checks. The specified 15–24% interval holds on every check on both the scored development cohort and the fresh cohort. This is an empirical result for those cohorts, with no guarantee for all possible draws. Reported timings use the final frozen runs. Preliminary tuning runs overlapped an archived GPU replay and are excluded from final timing.

## Audit trail

Run validate_r2.py to check the receipts, public and private table agreement, hashes, margin envelope, packet reproducibility, resource ratios and control failures. run-r2.sh takes implementation name, log label and optional replacement seed. Its per-run trap removes named containers. All final runs used the requested ARM64 tag, two CPUs, four thread limits of two, a 4 GiB cgroup, disabled network and GPU access. The audit in audit.py scans all shipped files and produces PUBLIC-HANDOFF.md. Calibration files are preliminary runs with provisional limits. Only the named final runs above count toward acceptance.""")
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
