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
dev,val=(M['oracle/'+k] for k in ('dev','validation'))
win=M['r1_winner/scored']
base=M['strong_competent_baseline/scored']
live=[c['metrics']['preview_peak5'] for c in read('r1_winner/scored')['cases'][4:16]]
offset=int((w/'validation.offset').read_text())
md=['# Round 2 engineering and verification report','']
def para(t):
    md.extend((t,''))
para('## Decision')
para('Ready for independent verification. The development and validation suites each passed all 19 cases. The five wrong controls earned zero on the frozen task. The archived winner exceeded the live ceiling on all 12 scans. The upgraded dynamic baseline missed a quantitative ceiling in '+str(base['failed_scans'])+' scans across '+str(base['failed_families'])+' physical families.')
para('## Reconstruction and acquisition')
para('The problem remains one unbinned, chronological, GPU cone-beam reconstruction. The official upstream checkout, article and file mapping are recorded in PROVENANCE.md. I checked the pinned checkout again. The camera transforms, Gaussian representation, temporal spline, cubic spatial FFD interface, and native rasterizer and voxelizer are on the evaluated path. The existing sm_121 CUDA sources are unchanged from the archive.')
para('The reference anatomy is an analytic thoracic and upper abdominal phantom. The ground truth comes from inverse warping, a local material balance, and 160-point cone-beam integration of the resulting voxel field. Each Gaussian transports its center and covariance and divides its canonical attenuation peak by the local determinant. With positive determinant this preserves integrated attenuation before finite support truncation. The new law is a synthetic material assumption. No patient or clinical efficacy claims are implied.')
para('At each physical detector site the deposited quanta change subsequent collection efficiency both locally and through column load. Nonlinear saturation and charge sharing precede two electronic lag banks. Resetting either bank leaves dose memory intact. A damaged sample is lost only after the physical history update. The verifier commits frames in order before scan creation and also checks interleaved replay. It measures the worst consecutive five-view window after registration. A rejected stream never reaches the offline worker. No later fit can undo a live failure.')
para('The verifier audits the transported peaks and weighted opacity gradients through both deformation grids in both rasterization paths and the voxelizer. A nonidentity CUDA projection must receive a finite, nonzero gradient in every fit. Independent volume and projection scoring uses the exported state. Unseen views are displaced by 37% of the arc from the contemporaneous camera. Mixed landmark, voxel and splat batches must agree with the separate deformation evaluations, including repeated and permuted times. The rank-four FFD probe, zero-lattice counterfactual, determinant bounds, mean-position gauge, finite differences and memory checks remain mandatory.')
para('## Reference solution')
para('The causal reference estimates shift from redundant optical channels, compensates the lag reservoirs, inverts the charge spread and dose-dependent response and updates the slow state in physical pixel coordinates. It uses the calibrated estimates for both camera construction and the quantitative fit. The optimizer seeds integrated attenuation from projection area and uses the axial centroid trajectory to initialize a smooth breathing mode. Other modes can fit hysteresis and cardiac motion. It regularizes the primary trajectory, fits the deformed peaks, means and covariances jointly and preserves the mass of each split pair using its actual scales. Temporal spacing is chosen away from a rounding discontinuity in the spline size. The solution has no access to case names, simulator parameters, masks, reference motion or tests.')
para('## Reproducibility and paired validation')
para(f'The acceptance limits and task hashes were frozen before drawing a fresh random seed offset of {offset}. Both suites use the same twelve programmed respiratory and cardiac drives and acquisition protocols. Validation changes all twelve subject seeds, including the organ geometry, lesions, attenuation, gantry start, irregular cadence where enabled, telemetry, noise and defects. This is a new-subject comparison under matched protocols. It does not establish margins for arbitrary new motion programs. Only the twelve seed literals differ between the two test directories. The validation copy stays private.')
para('The six families cover irregular breathing, hysteresis and cardiac motion, displaced half-fan truncation, limited arcs, low-dose panel stress, and compression and shear with origin or excursion changes. Each has two scans. Limits apply both to the unweighted mean and individually, with no half-fan or attenuation exceptions. Percent headroom equals 100 times one minus the measured error divided by its ceiling. The two columns for each cohort below report the margins of the pooled mean and the maximum across the twelve scans.')
md+=['| Error | Mean limit | Scan limit | Dev mean | Dev max | Dev margins (%) | Validation mean | Validation max | Validation margins (%) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for key,(mean,worst) in limits.items():
    row=f'| `{key}` | {mean} | {worst} |'
    for r in (dev,val):
        x,y=r['margin_pct'][key]
        row+=f' {r["means"][key]:.6f} | {r["worst"][key]:.6f} | {x:.2f} / {y:.2f} |'
    md.append(row)
md.append('')
para('## Docker receipts')
md+=['| Run under a-controls | Reward | Checks passed | Failed scans | Failed families | Verifier seconds |','|---|---:|---:|---:|---:|---:|']
for name,r in M.items():
    md.append(f'| `{name}` | {r["reward"]} | {r["counts"]["pass"]}/19 | {r["failed_scans"]} | {r["failed_families"]} | {r["seconds"]:.2f} |')
md.append('')
para('The build used the exact requested arm64 image tag. Each run had one GPU, two CPUs, 4096 MiB, no networking, four thread limits of two, automatic removal and explicit cleanup on exit. The same verifier scripts ran offline for all controls. Run directories contain image IDs, input hashes, wall clock stamps, console output and native reward and JSON receipts in `logs/verifier`. The verifier elapsed times below include case generation, a second reconstruction of the first scan and the independent image evaluation.')
for name in ['oracle/dev','oracle/validation']:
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
para('## Scope and reproduction')
para('The public smoke check passed. The public manifest covers the prompt, configuration and complete image context including the decompressed smoke arrays. There is no clinical scoring fixture in the image. The independent test suite is mounted only for verification. The code-path checks target ordinary implementations and are not a security boundary against malicious interpreter introspection. The simulation has no patient data. Repeatability means a stable verdict and agreement within the physical tolerances. CUDA splat reductions can vary between executions.')
para('From a-controls, verify the lock with `sha256sum -c frozen.sha256`. Build the image using the command in lock.sh without regenerating the validation seeds. Use `./run.sh oracle replay-dev` and `./run.sh oracle replay-validation "$PWD/validation"` for a replay. Substitute each control directory name for oracle with a new run label for controls. The script protects existing scored receipts. Run `python3 acceptance.py` to audit the original receipts. Earlier development experiments and pilots are excluded from this decision. B and C reports from the preceding round are historical.')
(a/'A-REPORT.md').write_text('\n'.join(md))
status=dict(status='ready_for_b',round=2,task_id=a.name,subdomain='T02_BIIP_TECH',stack='imaging-gpu',gpu_required=True,
    commit_sha=json.loads((a/'seed_spec.json').read_text())['head_sha'],wrong_controls_failed=5,
    r1_winner_reward=win['reward'],winner_failed_regimes=win['failed_scans'],
    strong_baseline_failed_regimes=base['failed_scans'],strong_baseline_failed_families=base['failed_families'],
    oracle_rewards={k:r['reward'] for k,r in M.items() if k.startswith('oracle/')},
    oracle_headroom_pct_by_suite={k:r['margin_pct'] for k,r in M.items() if k.startswith('oracle/')},
    minimum_runtime_factor=min(dev['runtime_factor'],val['runtime_factor']),timeout_sec=1800,
    validation_seed_offset=offset,private_receipts='a-controls/metrics.json',
    image=(w/'oracle/dev/image.txt').read_text().strip(),
    public_manifest_sha256=digest(a/'PUBLIC-HANDOFF.md'),report='A-REPORT.md')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
