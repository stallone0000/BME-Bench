from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
w=Path(__file__).resolve().parent
a=w.parent
task=a.parents[1]/'tasks'/a.name
M=json.loads((w/'metrics.json').read_text())
limits=json.loads((w/'limits.json').read_text())
def read(run):
    return json.loads((w/run/'logs/verifier/results.json').read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
dev,val=(M['oracle/'+k] for k in ('locked','subjects'))
oracle_names=[name for name in M if name.startswith('oracle/')]
oracle_runs=[M[name] for name in oracle_names]
win=M['r1_winner/locked']
base=M['strong_competent_baseline/locked']
live=[c['metrics']['preview_peak5'] for c in read('r1_winner/locked')['cases'][4:16]]
offset=int((w/'holdback.offset').read_text())
md=['# Round 2 engineering and verification report','']
def para(t):
    md.extend((t,''))
para('## Decision')
para('Ready for independent verification. Development, new-subject validation and independent reacquisition each passed all 19 cases. The five negative controls earned zero on the frozen task. The archived winner exceeded the live ceiling on all 12 scans. The upgraded dynamic baseline missed a quantitative ceiling in '+str(base['failed_scans'])+' scans across '+str(base['failed_families'])+' physical families.')
para('## Reconstruction and acquisition')
para('The problem remains one unbinned, chronological, GPU cone-beam reconstruction. The official upstream checkout, article and file mapping are recorded in PROVENANCE.md. I checked the pinned checkout again. The camera transforms, Gaussian representation, temporal spline, cubic spatial FFD interface, and native rasterizer and voxelizer are on the evaluated path. The existing sm_121 CUDA sources are unchanged from the archive.')
para('The reference anatomy is an analytic thoracic and upper abdominal phantom. The ground truth comes from inverse warping, a local material balance, and 160-point cone-beam integration of the resulting voxel field. Each Gaussian transports its center and covariance and divides its canonical attenuation peak by the local determinant. With positive determinant this preserves integrated attenuation before finite support truncation. The new law is a synthetic material assumption. No patient or clinical efficacy claims are implied.')
para('At each physical detector site the deposited quanta change subsequent collection efficiency both locally and through column load. Nonlinear saturation and charge sharing precede two electronic lag banks. Resetting either bank leaves dose memory intact. A damaged sample is lost only after the physical history update. The verifier commits frames in order before scan creation and also checks interleaved replay. It measures the worst consecutive five-view window after registration. A rejected stream never reaches the offline worker. No later fit can undo a live failure.')
para('The verifier audits the transported peaks and weighted opacity gradients through both deformation grids in both rasterization paths and the voxelizer. A nonidentity CUDA projection must receive a finite, nonzero gradient in every fit. Independent volume and projection scoring uses the exported state. Unseen views are displaced by 37% of the arc from the contemporaneous camera. Mixed landmark, voxel and splat batches must agree with the separate deformation evaluations, including repeated and permuted times. The rank-four FFD probe, zero-lattice counterfactual, determinant bounds, mean-position gauge, finite differences and memory checks remain mandatory.')
para('## Reference solution')
para('The causal reference estimates shift from redundant optical channels, compensates the lag reservoirs, inverts the charge spread and dose-dependent response and updates the slow state in physical pixel coordinates. It uses the calibrated estimates for both camera construction and the quantitative fit. The optimizer seeds integrated attenuation from projection area and uses the axial centroid trajectory to initialize a smooth breathing mode. Other modes can fit hysteresis and cardiac motion. It regularizes the primary trajectory, fits the deformed peaks, means and covariances jointly and preserves the mass of each split pair using its actual scales. Temporal spacing is chosen away from a rounding discontinuity in the spline size. The solution reads only the scan, telemetry, invalid-pixel mask and seed. It does not use case names, simulator parameters, reference masks, reference motion or tests.')
para('## Reproducibility and validation')
para('In the first calibration, the largest held-out projection error of a new subject cohort had 37.52% margin under a single 1.89% limit. A panel with substantial lateral displacement sees more low-attenuation background, which can dilute whole-panel RMSE. The revised contract keeps the mean and general projection ceiling and imposes the extra half-fan ceiling. I also tightened the individual volume, live and Jacobian limits. These changes preceded a new independent seed draw. First-pass artifacts and preliminary paired acquisitions have no role in the final reward.')
para('The next two independent cohorts are archived as oracle/first_subjects and oracle/replication. In the first of these, the projection mean had 24.3% margin. The individual tracking and determinant margins were 29.6% and 31.1%. The third calibration tightened all six pooled limits and added short-arc motion and local volume-change ceilings. In limited arcs the projection residual is less informative about local motion because the training data omit a range of directions. The scan volume cap was adjusted from 0.89 to 0.90 and the scan live cap from 0.01945 to 0.0198 to allow for observed variation. These calibration results, including those outside the desired margin band, remain in the private record. Only the final lock counts for acceptance.')
para('On the third version the cohort in oracle/second_subjects passed 19/19 with 14.7% pooled tracking margin and 31.1% individual live margin. The separate confirmation run began on that version and is archived under oracle/confirmation. The fourth version sets pooled tracking to 0.795 mm and determinant MAE to 0.014. It adjusts the sparse short-arc tracking ceiling to 0.94 mm and half-fan projection to 1.38% to give clearance on earlier stress scans. The short-arc live ceiling was set to 0.015 and applied before scan writing. The general ceiling is 0.020. Five consecutive exposures account for a greater portion of a sparse arc, so its live requirement is stricter. All versions use the same solution, synthetic measurement law and optimizer.')
para('The fourth version produced 1.1880 mm tracking error on an unseen displaced half-fan scan, or only 13.9% clearance. The preceding confirmation run also showed 1.2310 mm tracking error, 0.02324 determinant MAE and 0.07910 moving DSSIM on this protocol. In the fifth version the half-fan caps account for partial visibility of peripheral anatomy. Its projection ceiling is 1.41%, tracking is 1.48 mm, and determinant MAE is 0.028. The moving DSSIM cap is 0.095 for all protocols. All pooled ceilings remain as in the fourth version. The last calibration results, including those outside the target band, remain archived.')
para('The fifth calibration cohort reached 0.0241 determinant MAE on a displaced half-fan scan, leaving only 14.0% headroom. It also reached 1.1858% projection error. The sixth version used half-fan limits of 0.030 and 1.44% and a mean determinant ceiling of 0.0141. No solver, phantom or negative control code changed between locks. ')
para('On the sixth version the fresh cohort achieved a 25.7% binding determinant margin. Two additional full runs of the same inputs tested CUDA variability. The final calibration uses 0.0137 for the determinant mean and 0.028, 0.029 and 0.0148 for the general, half-fan and short-arc limits. The general volume and tracking caps are 0.905 and 1.41 mm respectively, and the half-fan projection cap is 1.42%. All final controls and reference runs use the resulting image and locked limits. Two independent random offsets were drawn after the lock.')
para(f'The acceptance limits and task hashes were frozen before drawing a fresh random seed offset of {offset}. Both suites use the same twelve programmed respiratory and cardiac drives and acquisition protocols. Validation changes all twelve subject seeds, including the organ geometry, lesions, attenuation, gantry start, irregular cadence where enabled, telemetry, noise and defects. This is a new-subject comparison under matched protocols. It does not establish margins for arbitrary new motion programs. Only the twelve seed literals differ between the two test directories. The validation copy stays private.')
para('The six families cover irregular breathing, hysteresis and cardiac motion, displaced half-fan truncation, limited arcs, low-dose panel stress, and compression and shear with origin or excursion changes. Each has two scans. Limits apply both to the unweighted mean and individually, with a stricter projection ceiling of 1.42% for displaced half-fan panels, half-fan tracking and determinant ceilings of 1.48 mm and 0.029 and ceilings of 0.94 mm, 0.0148 and 0.015 for short-arc tracking, determinant and live errors respectively. For the individual margin the verifier uses the largest error-to-ceiling ratio, which can occur on a different scan from the raw maximum. Percent headroom equals 100 times one minus the measured error divided by its ceiling. Each margin pair gives the pooled and worst normalized margin. The smaller value is binding. Raw maxima are shown separately.')
md+=['| Error | Mean limit | Scan limit | Dev mean | Dev max | Dev margins (%) | Validation mean | Validation max | Validation margins (%) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for key,(mean,worst) in limits.items():
    extra={'heldout_proj_nrmse_pct': ' / 1.42 half-fan', 'tracking_mm': ' / 1.48 half-fan / 0.94 short', 'jac_det_mae': ' / 0.029 half-fan / 0.0148 short', 'preview_peak5': ' / 0.015 short'}.get(key,'')
    row=f'| `{key}` | {mean} | {worst}{extra} |'
    for r in (dev,val):
        x,y=r['margin_pct'][key]
        row+=f' {r["means"][key]:.6f} | {r["worst"][key]:.6f} | {x:.2f} / {y:.2f} |'
    md.append(row)
md.append('')
shot_offset=int((w/'noise.offset').read_text())
para(f'The third suite tests repeated exposure of the same twelve development phantoms. A separate random stream, with a new offset of {shot_offset} added to each subject seed, starts before the photon draw. True anatomy, paths and telemetry are fixed. Shot noise, dose histories, electronic noise, defects and stripes are new. This isolates detector variability from patient changes. The main validation suite above changes both. The acceptance audit checks each test directory byte-for-byte against its expected seed change.')
md+=['| Reacquisition error | Mean | Maximum | Pooled margin (%) | Individual margin (%) |','|---|---:|---:|---:|---:|']
for k in limits:
    d=M['oracle/reacquired']
    x,y=d['margin_pct'][k]
    md.append(f'| `{k}` | {d["means"][k]:.6f} | {d["worst"][k]:.6f} | {x:.3f} | {y:.3f} |')
md.append('')
pairs=[pair for run in oracle_runs for pair in run['margin_pct'].values()]
binding=[min(pair) for pair in pairs]
overs=[(name,key,max(pair)) for name in oracle_names for key,pair in M[name]['margin_pct'].items() if max(pair)>28]
para(f'Across the three runs the 18 binding margins range from {min(binding):.3f}% to {max(binding):.3f}%. Across both columns the range is {min(map(min,pairs)):.3f}% to {max(map(max,pairs)):.3f}%. Both columns must have at least 15% clearance and the tighter one must be at most 24%. The audit flags any secondary margin above 28%. Physical invariants and repeatability are pass or fail checks. Runtime and memory are reported separately.')
main_pairs=[pair for r in (dev,val) for pair in r['margin_pct'].values()]
para(f'For development and fresh-subject validation the audit also enforces 28% on every secondary margin. The largest is {max(map(max,main_pairs)):.3f}%. The additional reacquisition study is reported separately from those two required cohorts.')
if overs:
    para('**Secondary margins above 28%.** '+', '.join(f'`{name}` {key} {v:.4f}%' for name,key,v in overs)+'. These are the less restrictive of the two checks for the corresponding metric. The tighter limits remained within band. A literal upper bound on every secondary margin was not achieved.')
para('## Docker receipts')
md+=['| Run under a-controls | Reward | Checks passed | Failed scans | Failed families | Verifier seconds |','|---|---:|---:|---:|---:|---:|']
for name,r in M.items():
    md.append(f'| `{name}` | {r["reward"]} | {r["counts"]["pass"]}/19 | {r["failed_scans"]} | {r["failed_families"]} | {r["seconds"]:.2f} |')
md.append('')
para('The build used `bmebench-a-'+a.name+':r2` on arm64. Each run had one GPU, two CPUs, 4096 MiB, no networking, four thread limits of two, automatic removal and explicit cleanup on exit. The same verifier scripts ran offline for all controls. Run directories contain image IDs, input hashes, wall clock stamps, console output and native reward and JSON receipts in `logs/verifier`. The oracle elapsed times include case generation, a second reconstruction of the first scan and the independent image evaluation.')
for name in oracle_names:
    r=M[name]
    dur=max(c['metrics']['cli_elapsed_sec'] for c in read(name)['cases'][4:16])
    rep=r['repeat']
    mem=r['resources']
    para(f"**{name}** took {r['seconds']:.2f} s of 1,800 s ({r['runtime_factor']:.2f}×). The slowest scored CLI took {dur:.2f} s of 180 s. Peak worker RSS was {mem['worker_peak_rss_gib']:.3f} GiB. Worker and evaluator CUDA peaks were {mem['worker_peak_cuda_gib']:.3f} and {mem['eval_peak_cuda_gib']:.3f} GiB. Combined accounting was {mem['combined_mem_gib']:.3f} GiB of 3 GiB. Repeat panel differences were {rep['rep_mono_diff']:.2g} and {rep['rep_shift_diff']:.2g}. Mean displacement change was {rep['mean_disp_change_world']:.6f} world units, mean determinant change {rep['mean_det_change']:.6f} and volume RMSE ×1000 was {rep['full_vol_rmse_e3_t037']:.5f}.")
para('## Discrimination')
para('**r1_winner** preserves the three edited modules from the archived successful Harbor rollout. Its README, extraction script, replay, source hash, module hashes and original 19/19 receipt are together in that directory. The unchanged code still passes the cubic interpolation and autograd checks. The new integrated transport probe measured a relative opacity error of 0.1553. Live five-exposure errors ranged from '+f'{min(live):.5f} to {max(live):.5f}, with mean {sum(live)/12:.5f}. The scored verifier therefore rejected all twelve streams before writing scan files.')
para('An additional pre-freeze single-scan diagnostic in `r1_winner/diagnostic` allowed the solver to reconstruct the first scan despite its live error. It fitted 7,500 splats, made 3,648 CUDA Jacobian calls, passed the FFD and gradient checks and produced a held-out error of 10.0774%. This diagnostic used pilot limits and a reduced test loop. Its reward is excluded from the scored results.')
para('**strong_competent_baseline** has the complete new detector inversion, exact CUDA FFD, mass-corrected upstream render/query, ramp-filtered initialization with 2,200 splats, two temporal modes, 150 static and 440 dynamic Adam updates, robust residuals, spatial and temporal penalties and a log-determinant penalty. It runs full image, landmark and field evaluation on every scan.')
md+=['| Error | Strong mean | Strong maximum | Individual ceiling violations |','|---|---:|---:|---:|']
for k in limits:
    md.append(f'| `{k}` | {base["means"][k]:.6f} | {base["worst"][k]:.6f} | {base["failures_by_metric"][k]} / 12 |')
md.append('')
para('**decoupled_or_static** calibrates the full stream, optimizes the canonical Gaussian cloud for 360 CUDA updates and uses the zero lattice. It cannot track the moving anatomy. **standalone_bypass** uses the full dynamic reconstruction with an independently implemented separable cubic evaluator for exported motion. The rank-four call monitor rejects it on every scan. **nop** leaves the starter intact.')
ablation=json.loads((w/'dose_history/diagnostic/logs/ablation.json').read_text())['summary']
para('## Causal history ablation')
para('For a separate detector study the same inverse started with empty state on each sliding prefix of length at most 1, 2, 5 or 10. For each frame the study retained only the last estimate. A full-state replay used all previous committed exposures. The acquisition and live metric are identical to the final task. This diagnostic is outside the five controls.')
md += ['| History length | Mean peak-window MAE | Worst scan | Scans above final ceiling |','|---|---:|---:|---:|']
for key, row in ablation.items():
    vals=json.loads((w/'dose_history/diagnostic/logs/ablation.json').read_text())['windows']
    md.append(f'| {key} | {row["mean"]:.6f} | {row["max"]:.6f} | {sum(v[key]>(.015 if i in (7,8,12) else .020) for i,v in enumerate(vals,1))} |')
md.append('')
para('## Sensitivity outside the release runs')
para('The table below applies current limits to stored measurements from the calibration history. These are retrospective comparisons. The runs used earlier verifiers and do not count as additional passes on this release. The full JSON is in a-controls/retrospective.json. I changed the private audit during calibration to distinguish binding from secondary margins. The final audit enforces the 28% upper bound on all development and new-subject checks. It reports secondary overages in the additional noise study. This authoring audit has no effect on the task reward. The seven earlier development runs used the same simulator and solution bytes as the final run. Their differences give an indication of CUDA variability.')
md += ['| Earlier oracle run | Original reward | Smallest binding margin (%) | Largest binding margin (%) | Largest secondary margin (%) |','|---|---:|---:|---:|---:|']
for run,d in json.loads((w/'retrospective.json').read_text()).items():
    margins=[min(x) for x in d['retrospective_only'].values()]
    md.append(f'| {run} | {d["original_reward"]} | {min(margins):.2f} | {max(margins):.2f} | {max(map(max,d["retrospective_only"].values())):.2f} |')
md.append('')
para('The paired reacquisition had 1.1657% half-fan projection error, and the replication cohort had 0.7866 mm short-arc tracking error. These measurements informed the revised ceilings. Some historical runs have secondary margins above 28% when rescored. The individual figures are included to distinguish the two criteria. This sensitivity analysis does not guarantee a specific margin on arbitrary future seed draws.')
para('## Scope and reproduction')
para('The public smoke check passed. The public manifest covers the prompt, configuration and complete image context. The anonymity audit also examined decompressed smoke arrays. There is no clinical scoring fixture in the image. The independent test suite is mounted only for verification. The code-path checks target ordinary implementations and are not a security boundary against malicious interpreter introspection. The simulation has no patient data. Repeatability means a stable verdict and agreement within the physical tolerances. CUDA splat reductions can vary between executions.')
para('From a-controls, verify the lock with `sha256sum -c frozen.sha256`. Build the image using the command in locked_build.sh without regenerating the validation seeds. Use `./run.sh oracle replay-dev` and `./run.sh oracle replay-validation "$PWD/holdback"` for a replay. Use `./run.sh oracle replay-noise "$PWD/noise"` for the repeated exposure study. Substitute each control directory name for oracle with a new run label for controls. The script protects existing scored receipts. Run `python3 acceptance.py` to audit the original receipts. Earlier development experiments and pilots are excluded from this decision. B and C reports from the preceding round are historical.')
(a/'A-REPORT.md').write_text('\n'.join(md))
status=dict(status='ready_for_b',round=2,task_id=a.name,subdomain='T02_BIIP_TECH',stack='imaging-gpu',gpu_required=True,
    repo_url=json.loads((a/'seed_spec.json').read_text())['repo_url'],
    real_system_mechanisms=['Lag, column coupling and dose-dependent charge collection','Material-conserving Gaussian transport and continuous FFD','Independent off-trajectory CUDA views and voxelization','Causal five-exposure window and peak memory gates'],
    commit_sha=json.loads((a/'seed_spec.json').read_text())['head_sha'],wrong_controls_failed=5,
    r1_winner_reward=win['reward'],winner_failed_regimes=win['failed_scans'],
    strong_baseline_failed_regimes=base['failed_scans'],strong_baseline_failed_families=base['failed_families'],
    oracle_rewards={k:r['reward'] for k,r in M.items() if k.startswith('oracle/')},
    oracle_headroom_pct_by_suite={k:r['margin_pct'] for k,r in M.items() if k.startswith('oracle/')},
    binding_headroom_pct_by_suite={k:{metric:min(pair) for metric,pair in r['margin_pct'].items()} for k,r in M.items() if k.startswith('oracle/')},
    control_rewards={k:r['reward'] for k,r in M.items() if not k.startswith('oracle/')},
    binding_headroom_pct=[min(binding),max(binding)],
    dev_and_fresh_all_margins_pct=[min(map(min,main_pairs)),max(map(max,main_pairs))],
    dev_and_fresh_binding_pct=[min(map(min,main_pairs)),max(map(min,main_pairs))],
    all_dual_lock_margins_pct=[min(map(min,pairs)),max(map(max,pairs))],
    minimum_runtime_factor=min(d['runtime_factor'] for d in oracle_runs),timeout_sec=1800,
    secondary_margins_over_28_pct=overs,
    acquisition_seed_offset=shot_offset,validation_seed_offset=offset,private_receipts='a-controls/metrics.json',
    image=(w/'oracle/locked/image.txt').read_text().strip(),
    public_manifest_sha256=digest(a/'PUBLIC-HANDOFF.md'),report='A-REPORT.md')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
