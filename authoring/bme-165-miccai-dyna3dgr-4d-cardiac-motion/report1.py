from verify1 import *
verify()
names=['r0_winner','strong_competent_baseline','adaptive_joint','decoupled_or_static','standalone_bypass','nop']
runs=['dev1','dev2','fresh1','fresh2']
def details(run,key):
    return read(run)[0][key]["details"]
def fmt(x):
    return f'{x:.7g}'
def row(fields):
    return '| '+' | '.join(map(str,fields))+' |\n'
def table(header,body):
    return row(header)+row(['---']*len(header))+''.join(map(row,body))
def resources(run):
    v,time=read(run)
    calls=v['native_library_used_in_fit']['details']
    return [run,(base/run/'reward.txt').read_text().strip(),round(time,3),round(1200/time,2),
            v["memory_budget_3gib"]["details"]["peak_rss_mb"],calls["total_native_calls"]]
def failures(run):
    v,_=read(run)
    return [sum(not x for x in c['details']['axis_pass'].values()) for k,c in v.items()
            if c['family']=='accuracy' and k not in ('pooled','worst_regime')]
entries=[(run,key,details(run,key)) for run in ['dev1','fresh1'] for key in ['pooled','worst_regime']]
axes=list(entries[0][2]['metrics'])
headroom=[h for _,_,v in entries for h in v['headroom_pct'].values()]
wall=max(read(r)[1] for r in runs)
margin=1200/wall
J=[j for r in runs for c in read(r)[0].values() if c['family']=='invariants' for j in c['details']['J_range']]
iso=max(c['details']['iso_error'] for r in runs for c in read(r)[0].values() if c['family']=='invariants')
native=max(max(details(r,'all_168_fitted_frames_forward_backward')[x] for x in ('render_max_ratio','backward_max_ratio')) for r in runs)
report="""# Round 1 engineering and verification report

## What changed

The target remains a single offline myocardial inverse problem on the ARM64 imaging base, using two CPUs and no GPU. The pinned release and paper mapping are in PROVENANCE.md. The ED scaffold, normalized control response, full anisotropic physical Gaussian sum, native record gradients and patient-specific 4D fit remain on the critical path. Retained the upstream component license. The extensions below are synthetic phantom physics. There is no patient cohort, claimed clinical threshold or live agent difficulty result for this round.

The displacement gradient now rotates, shears and changes the volume of every element. The intrinsic log-shape field conserves volume at every node. A Jacobian-dependent peak preserves the untruncated equilibrium integral. The orientation and volume gate runs at the seven samples and at three interior fractions of every interval. The guard applies at the sampled centers only. A spatially selective pulse at the moving center alters all later readouts through relaxation, even after a missing slice. A time-dependent slice profile precedes exposure, and the interleaved receive gain can jump between frames. The reconstruction target removes all these acquisition effects. Shape, displacement, density and temporal errors can no longer compensate for one another by fitting the measured intensities alone.

The task tree includes the adapted verifier so the old grader cannot silently score the new interface. It keeps the reviewed native proxy, including custom symbol access. It adds independent equilibrium records, changed truth and acquisition, a zero-peak and asymmetric probe, intrinsic product and path checks and separate pooled and worst-regime gates. The public smoke only exercises a tiny static signature. The handoff contains the public checksums. Prior B and C reports and Harbor receipts refer to Round 0.

## Recovery and discrimination

The valid second trial had no final workspace export. Replayed the recorded source edits, verified both final byte counts, then ran the two unchanged files against the archived tests. The archived reward was reproduced at 1.0 and all 60 per-sequence and five pooled scalar results were identical. The winning solver still passed all four native checks, including 168 fitted frames. The recovered source hashes in runs/r1/original/sources and runs/r1/r0_winner/sources match. The test counted 7,840 render and 2,856 custom calls in the winning Gauss–Newton fit. It required no backward calls during fitting. Its failure is measurable even when ignoring the new isochoric invariant.

"""
report+=table(['Control','Distal loss','Gain jump','Oblique delay','Slab loss','Pooled failures','Reward'],
 [[n,*failures(n),sum(not x for x in details(n,'pooled')['axis_pass'].values()),'0.0'] for n in names])
report+="""
Entries count failed axes out of five. All controls completed inference. The static-shape control fits motion and drift with the correct acquisition physics while holding ED calibration and unit shape. The standalone control uses smoothed subvoxel FFT correlation with a repaired native kernel available but unused inside the fit. The no-op leaves the workspace untouched.

The strong control differentiates the complete recurrent measurement model, including spatial derivatives, isochoric log scales, conserved amplitude, drift, profile and exposure. It uses response whitening, a spatial kernel prior, time-normalized acceleration, bounded contrast, pseudo-Huber continuation, two ghost corrections and up to 252 L-BFGS-B iterations. The extra adaptive joint control estimates a temporal subspace after bulk removal. Both share the repaired adjoint. Neither uses truth or a case lookup.

"""
report+=table(['Pooled errors']+axes,[[n,*map(fmt,details(n,'pooled')['metrics'].values())] for n in names])
report+="""
## Oracle and numerical audit

The oracle begins with full spatiotemporal estimation and then fits separate pairs of temporal modes for motion and intrinsic strain. The secondary modes start from a delayed interpolant of the fitted cycle. Both modes and their spatial coefficients are optimized with free bulk translation and anatomical regularization in wall coordinates. The fit uses analytic reverse propagation through recovery, density and precision and the exact adjoint of the two acquisition operators. The compiled native renderer and gradient run inside the optimization. An iterated estimate of shifted replicas and a bounded final loss reduce corruption bias. The reference uses only supplied inputs.

"""
report+=f"""All four paired oracle runs and the additional concurrent validation passed {len(read('dev1')[0])} checks each. The worker's repeat had zero discrepancy. Across separate containers, the entire sequence and group metric vectors, determinant ranges, native discrepancy maxima and decisions agreed exactly for each seed. J ranged from {min(J):.7f} to {max(J):.7f}. Maximum intrinsic product error was {iso:.3g}. The largest fitted native error divided by its allowed error was {native:.3g}. The independent derivative audit in runs/r1/differential.log tested ten directions before and after the parameter reduction, with maximum absolute error below 4.4e-8 and mass discrepancy below 4e-14 excluding the common Gaussian constant.

## Continuous gates

The 24 independent cases span two myocardial layouts and four regimes with six variants each. Distal dropout, interleaved gain reversal with heavy mixing, oblique asymmetric response with regional delay and contiguous slab loss stress different parts of the inverse. All include noise, impulses, block loss, ghosts and varied tilt and timing. For each axis compare the arithmetic mean of the sequence RMS errors and the largest within-regime RMS of Q-weighted sequence errors across the four regimes with separate absolute limits. No normalization by oracle output or hidden per-case thresholds. Headroom is 100 times one minus error divided by ceiling. Each non-maximal regime is also subject to that same worst-case cap. The binding margins span {min(headroom):.3f}% to {max(headroom):.3f}%.

"""
report+=table(['Axis','Gate','Ceiling','Dev','Dev margin','Validation','Validation margin'],
 [[axis,key,fmt(d['limits'][axis]),fmt(d['metrics'][axis]),f"{d['headroom_pct'][axis]:.3f}%",fmt(f['metrics'][axis]),f"{f['headroom_pct'][axis]:.3f}%"]
  for axis in axes for key in ('pooled','worst_regime') for d,f in [(details('dev1',key),details('fresh1',key))]])
report+='\n'+table(['Suite','Q-weighted regime RMS']+axes,[[r,k,*map(fmt,c['details']['metrics'].values())] for r in ['dev1','fresh1'] for k,c in read(r)[0].items() if c['family']=='accuracy' and k not in ('worst_regime','pooled')])
report+="""
## Execution receipts

"""
report+=table(['Run','Reward','Verifier s','1200 s / wall','Worker MiB','Fit native calls'],[resources(r) for r in ['original']+runs+['concurrent_validation']+names])
report+=f"""
The original replay used the archived 600 s grader. Its multiplier in the table uses the new allocation only for comparison. The slowest of the two development and two validation timings took {wall:.3f} s, giving {margin:.2f}× headroom. Each run used a separate offline Docker container with --rm, two CPU slots and 4096 MiB, on the ARM64 imaging base. Validation used the exact same verifier with only the root seed changed. The numerical worker ran without privileges and had its own 1140 s deadline and 3072 MiB RSS bound. Wall times include compilation and independent evaluation. The elapsed times are specific to this shared host. In addition, the second fully concurrent validation run (runs/r1/concurrent_validation) scored 1.0 with exactly matching results but took 300.770 s wall time (166.608 CPU s). This is 3.990×, 0.770 s outside the 4× timing target, with the control and oracle containers contending for the same CPU set. The fresh2 timing in the table is a separate rerun of the identical verifier, seed and solution launched after that batch of oracle jobs completed. The 4× timing is demonstrated on both suites, with no guarantee under arbitrary host contention.

"""
report+=(a/'validation-note.md').read_text()
report+="""
The reproducible entry point is ./reproduce.sh. The copy at runs/r1/frozen/tests preserves the Role A verifier for replays if the independent reviewer replaces the task tests. The SHA-256 manifest of the entire handoff task is in runs/r1/task.sha256. The independent audit at runs/r1/audit.log checks response derivatives, the composite row norm, both aggregations and public limits. Each private run in runs/r1 records source hashes, reward, all gate measurements, cgroup CPU and peak bytes. verify1.py checks replay equality, native checks, deterministic metrics, control failures, margins and time. The build tag is removed after verification. This is direct Docker verification for Role A. Independent Role B review and Harbor runs remain pending.
"""
(a/'A-REPORT.md').write_text(report)
status=json.loads((a/'A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=len(names),strong_baseline_failed_regimes=4,
 real_system_mechanisms=['Anisotropic native cardiac volume rendering and reverse derivatives','Isochoric log shape, covariance transport and equilibrium spin conservation','Material RF history with T1 recovery and coupled slice response','Joint receiver drift, deformation and equilibrium reconstruction'],
 oracle_runs={r:1. for r in runs},controls={n:0. for n in names},original_replay=1.,
 binding_margin_pct=[min(headroom),max(headroom)],slowest_paired_run_seconds=wall,runtime_factor=margin,
 validation_seed=int((a/'holdout1.seed').read_text()),evidence='runs/r1',
 concurrent_validation=dict(reward=1.,elapsed_sec=300.77,runtime_factor=1200/300.77),
 graded_sequences=24,regimes=4,check_count=38)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
