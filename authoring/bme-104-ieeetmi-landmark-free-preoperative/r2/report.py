from rescore import read,limits,regimes,metrics,p,task
import json, statistics, hashlib
a=p.parent
oracle=['dev','repeat','validation','validation-repeat']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','instantaneous']
runs={name:read(name) for name in oracle+controls}
dev=runs['dev']
val=runs['validation']
winner=runs['r1_winner']
strong=runs['strong_competent_baseline']
inst=runs['instantaneous']
assert dev['seed']==947263 and val['seed']==int((p/'unseen.seed').read_text())
assert all(runs[k]['reward']==1. for k in oracle)
assert all(runs[k]['reward']==0. for k in controls)
assert len(winner['scores'])==64 and winner['limit_error']=='480 s'
lower=sum(v[1] for v in winner['scores'])/126
assert lower>limits[1][0]
for k in (strong,inst,runs['decoupled_or_static']):
    assert len(k['scores'])==126 and 'error' not in k and len(k['failed'])>=4
for one,two in [('dev','repeat'),('validation','validation-repeat')]:
    assert runs[one]['cases']==runs[two]['cases']
    assert runs[one]['seed']==runs[two]['seed']
    assert runs[one]['families']==runs[two]['families']
margins=[v for x in (dev,val) for row in x['margins'] for v in row]
assert min(margins)>=15 and max(margins)<=24
time=max(runs[k]['time'] for k in oracle)
worker=max(runs[k]['worker_sec'] for k in oracle)
headroom=min(480/worker,600/time)
assert headroom>=4,headroom
def mean_bed(run,e):
    return statistics.fmean(row[2] for row in run['scores'][e::7])
assert all(inst['scores'][e::7]==dev['scores'][e::7] for e in range(3))
def line(*items):return '| '+' | '.join(map(str,items))+' |\n'
out=f"""# Role A verification for Round 2

**Ready for Role B.** The unmodified previous winner scored 1.0 on its original verifier and 0.0 on this release. The watchdog stopped it after 64 valid commitments. Its first four already exhausted the full material and bed budgets. The upgraded heuristic failed in all six regimes. The reference passed all 278 checks twice on each of two seeds with identical case records within each pair. The 36 binding margins span {min(margins):.2f}% to {max(margins):.2f}%. The minimum runtime headroom is {headroom:.2f}×.

## What changed

Each synthetic patient now has three exposed probes and four retraction acquisitions. Every acquisition interleaves two row fields. Camera rotation, translation, depth gain and spatial bias differ between fields. Three broad displacement rates change the tissue during readout. The registration target is the midpoint between the exposures. The same rates affect the nonlinear response to pressure and traction both immediately and through a separate delayed state. The bed also depends on visible deformation and the committed relaxation of six hidden modes. A rank bound on the three probe drives and separate metric observability bounds on both fields prevent unconstrained hidden motion.

The runner sends one raw frame at a time to an unprivileged worker. An independent process replays the 1,630 returned numbers, checks the signed volume of every centroid tetrahedron, commits the response and then sends the next frame. Four Bernstein coefficients bound the complete linear transition between successive object-space meshes. A private test constructs a half turn with equal signed endpoint volumes and a collapsed midpoint. The new barrier rejects it. The other hard checks include normal direction, edges, finite output, pose support and conditioning, renderability and depth. The accuracy locks cover 126 epochs pooled, six means of 21 epochs and 18 means of seven epochs. All 150 accuracy checks, 126 frame checks and both execution checks must pass.

The original camera lift, descriptor confidence, determinant-corrected rigid fit, Euler correction, attention and gated pyramid remain grounded in the pinned checkout. Re-extraction reproduced the operator bytes exactly. See PROVENANCE.md and r2/integrity.log. The sensor and tissue laws extend the registration problem on synthetic meshes. These are benchmark engineering limits without clinical validation. The public smoke check only exercises wiring. The full Round 1 B report was reviewed before editing. The prior reports and independent verdicts apply only to their original releases.

## Recovery and competing implementations

The Harbor trial retained the edit commands. From the benchmark root, `python3 -B authoring/{a.name}/r2/recover.py` extracts the persistent edits, applies them to the archived stubs and verifies all six files under a-controls/r1_winner. An offline replay of the recovered source on the archived task exactly reproduced the 242 original records, including unrounded scores and family totals. See r2/edits.sh, r2/recovery.log and r2/recovered.json. The active adapter and packet format are byte-compatible. No source patch or compatibility wrapper intervenes. The prior winner models one acquisition pose and a fixed two-load response. The 480 s watchdog expired after 64 commits. Each error is nonnegative. Even crediting the 62 missing frames with perfect predictions, the pooled material score would be at least {lower:.5f} mm against 0.111 mm. The first four frames alone breach the full material and bed budgets. All six pooled ceilings are provably missed by frame 50. The verifier leaves aggregate cases unscored on timeout. The separate certificate in r2/prefix.py and prefix.log uses only the graded frame scores and the full denominator. This proves an accuracy failure independent of speed.

The reference bootstraps the two views from descriptor mixtures, balances the rigid nominations and fits a shared motion field with view-specific poses, calibration and first-hit constraints. It models the residual wave in the observations. It tracks both histories and calibrates the nonlinear pressure response on the three exposed epochs. The upgraded baseline retains the two poses, calibrated ranges, dense triangle Jacobians, descriptor terms, rate history and full response law. It treats the small unresolved tissue field as model noise with a robust variance floor. It completes every geometry check. The static control uses robust similarity consensus with zero mode commands. The standalone registration replaces the fixed adapter and fails the digest check. The untouched starter exits on its missing method.

The extra instantaneous control uses the same joint estimator and the current rate but omits delayed rate accumulation. Its scores for all three probes per patient match the reference exactly. At first occlusion mean bed error rises from {mean_bed(dev,3):.6f} to {mean_bed(inst,3):.6f} mm. This isolates dependence on earlier intra-acquisition motion even when the entire committed coefficient history is available.

## Docker evidence

The release used the offline ARM64 imaging base, two CPUs and 4 GiB per container. No GPU was reserved. Data were generated privately under the verifier. All runs used disposable containers. Times include installation and verification inside each container. Unreached cases count as failures. A dash denotes an unavailable statistic.

| Run | Reward | Passes of 278 | Frames | Failed regime means | Worker s | Total s | Sampled peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for k,x in runs.items():
    out+=line(k,x['reward'],x['counts']['pass'],len(x['scores']),len(x['failed']) if 'failed' in x else '—',f"{x['worker_sec']:.3f}" if 'worker_sec' in x else '—',f"{x['time']:.3f}",f"{x['peak_bytes']/2**20:.1f}")
out+=f"""
The 480 s worker watchdog has {480/worker:.2f}× headroom. The 600 s outer verifier has {600/time:.2f}× headroom. The longest intervals are from the four release runs. An earlier development implementation took 140.4 worker seconds under contention. Fusing the dense mode derivatives and shortening the refinement schedule reduced the cost without changing the budgets. Pre-freeze records are separate in r2/history/pilots.

## Calibration and fresh validation

Development seed {dev['seed']} set the ceilings. The release manifest was written before the fresh random seed {val['seed']} was drawn. Validation changes only the private seed constant. Patient generation rejects invalid geometry or acquisitions using truth and measurement conditions only. Neither the solver nor its scores participate in generation. r2/audit.log records 504 exposure checks across both seeds with at least 170 reliable spike-free samples, 2,597 positive depths, 8.17 mm dilation distance and 0.0142 minimum augmented singular value. Independent checks include depth reprojection, material support, pressure response, motion rates, histories, closed edges, transition volumes, exact-truth scores and invalid packets.

Each value below is the pooled mean or the largest mean at the indicated scope. Margin is 100 × (1 − value / limit). The raw cases record every individual group. r2/rescore.py independently aggregates all locks from frame scores and verifies the contract table. No score offsets or floors are added.

| Scope | Axis | Limit | Dev | Dev margin | Validation | Validation margin |
|---|---|---:|---:|---:|---:|---:|
"""
for j,level in enumerate(['Pooled','Worst regime','Worst patient']):
    for i,key in enumerate(metrics):
        out+=line(level,key,limits[i][j],f"{dev['maxima'][j][i]:.8f}",f"{dev['margins'][j][i]:.2f}%",f"{val['maxima'][j][i]:.8f}",f"{val['margins'][j][i]:.2f}%")
out+="""
| Regime | Reference material mm | Winner material lower bound mm | Strong material mm | Strong missed axes |
|---|---:|---:|---:|---|
"""
for j,g in enumerate(regimes):
    prefix=winner['scores'][21*j:21*(j+1)]
    win=f"{sum(row[1] for row in prefix)/21:.6f}" if prefix else '—'
    out+=line(g,f"{dev['means'][g][1]:.6f}",win,f"{strong['means'][g][1]:.6f}",', '.join(key for i,key in enumerate(metrics) if strong['means'][g][i]>limits[i][1]))
out+=f"""
The previous winner completed the first three regimes and one frame of clipping. Its clipping bound divides that one error by the full 21 frames.

## Reproduction

Run `bash authoring/{a.name}/r2/reproduce.sh` at the benchmark root. It verifies manifests, rebuilds the designated image, audits both seeds, replays both reference pairs and all six controls, compares scores and removes the image. Evidence for the release lives under r2 in paired log and JSON files. PUBLIC-HANDOFF.md contains only public hashes and scope. Independent Round 2 verification remains with Role B.
"""
(a/'A-REPORT.md').write_text(out)
status=json.loads((p/'history/A-STATUS.json').read_text())
for key in ('r0_winner_reward','r0_recovery_exact_cases'):del status[key]
status.update(status='ready_for_b',round=2,oracle_verify_sec=time,oracle_worker_sec=worker,runtime_headroom=headroom,
    development_seed=dev['seed'],validation_seed=val['seed'],headroom_percent=[min(margins),max(margins)],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(strong['failed']),r1_winner_reward=winner['reward'],
    r1_recovery_exact_cases=242,r1_winner_commits=64,r1_winner_timeout=True,r1_pooled_material_lower_bound=lower,total_hidden_cases=278,observability_frames_verified=252,exposures_verified=504,
    control_rewards={k:runs[k]['reward'] for k in controls},manifest='r2/freeze.sha256',
    real_system_mechanisms=['interleaved camera and tissue motion','calibrated midpoint registration',
    'causal delayed rate and nonlinear pressure response','irreversible gated deformation history',
    'signed volume bounds across continuous transitions','dual-softmax and weighted rigid registration'])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(out)
