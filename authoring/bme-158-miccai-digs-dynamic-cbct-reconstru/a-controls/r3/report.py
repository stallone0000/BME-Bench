"""Assemble private report from frozen Docker and Harbor receipts."""
from verify import *
from comparison import comparison
import statistics as stats
def native(name):
    path,=Path('harbor/sql-158-'+name).glob('*/verifier/results.json')
    trial=json.loads((path.parents[1]/'result.json').read_text())
    assert not trial['exception_info']
    d=json.loads(path.read_text())
    assert d['reward']==float(name=='oracle')==trial['verifier_result']['rewards']['reward']==float((path.parent/'reward.txt').read_text()) and d['counts']['total']==19
    return d
boundary()
main=['dev1','dev2','unseen1','unseen2']
extra=['unseen3']+(['dev3'] if Path('results/dev3/end.txt').is_file() else [])
wrong=['nop','bypass','static','archive','strong','bstrong']
runs={tag:(comparison() if tag=='bstrong' else receipt(tag)) for tag in main+extra+wrong}
for tag in main+extra: score(runs[tag])
receipt('smoke')
h={tag:native(tag) for tag in ['oracle','nop']}
score(h['oracle'])
def scans(d):return d['cases'][4:16]
all_scans=[c['metrics'] for tag in main for c in scans(runs[tag])]
def m(d):return d['cases'][-3]['metrics']
def bounds(key):
    values=[s[key] for s in all_scans]
    if min(values)==max(values): return f'{min(values):.5g}'
    return f'{min(values):.5g} to {max(values):.5g}'
def maximum(key):return max(s[key] for s in all_scans)
def rr(d):return d['cases'][-1]['metrics']
def repsum(k):return max(runs[t]['cases'][-2]['metrics'][k] for t in main)
def margins(tag,k):
    metrics=m(runs[tag])
    return ' / '.join(f'{metrics[g+"_margins_pct"][k]:.2f}' for g in ['pooled','worst_scan'])
def failed_axes(d):
    return [[k for k in keys if c.get('checks',{}).get('sla_'+k) is False] for c in scans(d)]
def multi(d):return sum(len(v)>=2 for v in failed_axes(d))
strong=runs['strong']
assert multi(strong)>=4
assert len({c['family'] for c in scans(strong) if not c['passed']})>=3
assert all(c['checks'].get('dynamic_backward') and c['checks'].get('ffd_antibypass') for c in scans(strong))
assert sum(v>cap['LIMITS_MEAN'][k] for k,v in m(strong)['pooled_means'].items())>=2
for tag in ('archive','static'):
    assert sum('preview_peak5' in row for row in failed_axes(runs[tag]))==12
assert not any(c['checks'].get('rasterizer_deform_jac_cuda') for c in scans(runs['bypass']))
labels=['Untouched starter','Standalone FBP and axial translation','OLS panel and static fit','Verbatim archived winner','Joint harmonic FFD baseline','Archived reconstruction with independent detector and mass transport']
lines=['''# Role A repair and Docker verification, round 3

## Decision

Ready for independent Role B verification. Both round 2 findings arose from the same undisclosed spatial template. The round 2 measurements and status files from A, B and C refer to that superseded release. The current manifest and the frozen file hashes identify this revision.

## Fairness and physics

The solver receives raw measurements, instrument telemetry and public geometry. Its initial cloud consists of the 3,700 strongest sites of a ramp-filtered backprojection, with initial peaks normalized by measured integral and pixel area. Both spatial control lattices start at zero. The two temporal factors use a regularized fit to the flex-corrected detector centroid and its slope. Their signs follow the scan. The detector vertical coordinate comes from the public projection matrix. The optimizer uses equal bending weights along all axes, a spatial norm penalty, temporal smoothness, a penalty on departure from the measured time trace and local determinant penalties. No organ center, direction of breathing, simulator mode, fixed spatial displacement, patient label, seed-specific branch or coordinate-dependent spatial anchor enters the optimization.

Each exposure gets a robust optical fit and a flux consensus. The two lag stores, dose including column load, saturation, spatial sharing, scatter and spectrum are inverted causally. Defect recovery precedes lag updates. The solver shrinks noisy cosine coefficients in overlapping patches of square-root transmission. The verifier records each estimate before providing the next measurement. A fresh replay creates calibrated cameras and the solver fits unbinned projections.

The anonymous upstream Scene, camera transforms, temporal spline, GaussianModel interfaces and native CUDA extension remain in use. The live fit runs 32 static and 173 dynamic Adam steps with four views each. CUDA graph capture covers differentiable spline deformation and mass transport. The native rasterizer runs on each view with the local Jacobian and the deformed opacity. The exported query combines the spatial spline evaluations and their analytical derivatives after centering the time factors on all training timestamps. The verifier checks the opacity and its gradients through both rendering paths and voxelization. Independent dynamic volumes and withheld rays use the submitted geometry. The phantom's inverse material map and reference ray integration remain independent of that renderer.

A private quarter-turn and superior/inferior reversal test transforms measurements, angles, detector geometry, gauge readings and query points. It compares fitted fields in a common frame. Relative RMS differences were 2.29% for displacement and 2.95% for the displacement gradient. See `final-symmetry.log`. This is a numerical robustness test. Training and finite sampling do not guarantee bitwise equivariance. `cross.log` verifies exact equality of every one of 32 returned arrays per development scan when replaying the reference kernels with CUDA graphs. Only graph launch scheduling changed in the simulator. Unit, safety, anti-bypass, causal and independent scoring logic were retained.

## Calibration and release

The tables use the frozen release. Preliminary draws are included here to document the calibration history. Development and calibration use the same 12 prescribed acquisition protocols. The separate calibration offset was '''+Path('calibration.offset').read_text().strip()+'''. An initial holdout (offset 1467136055) passed twice. Its worst volume and live margins were only 11.52% and 8.71%. Both receipts remain under `initial/`. It became calibration data. The spatial solver stayed unchanged. Volume limits now allow for half-fan truncation while protecting full-fan fidelity. Preview limits account for the measured lag burden as well as geometry. The high-lag rule uses the public mixture sum, since a smaller current-exposure fraction amplifies inversion noise. `release.log` retains the re-evaluation of those measurements under the revised limits. A second draw (351239789) also passed twice. All pooled margins were in range, but the largest volume, structural and tracking margins were 25.84%, 24.95% and 24.99%. That cohort was retained as calibration data in `second/`. Three offline caps were tightened. A third holdout (1042647597) passed, but its maximum tracking error under standard geometry was 1.490 mm. The 1.63 mm ceiling left only 8.60%. That draw became calibration data in `third/`. The standard tracking ceiling rose to 1.78 mm. The half-fan and short-arc ceilings tightened to 2.03 and 1.30 mm to reflect the corresponding measured ranges. The pooled tracking ceiling did not change. The original development suite and all four calibration cohorts have pooled and worst margins between 15% and 24% on the revised limits. The solver hash is unchanged throughout. The solver and limits were frozen before the new independent draw with offset '''+Path('unseen.offset').read_text().strip()+'''. Only 12 subject seed literals change. This varies anatomy, sampling, panel faults and noise under the existing motion protocols. It does not validate unseen protocol families or clinical patients. The old privileged scores were excluded from ceiling selection. Half-fan scans cover more air and less peripheral anatomy. The live and reconstruction limits reflect these different measurement conditions.

Each cell gives pooled / worst-scan margin in percent. Both use 100 times one minus the error-to-ceiling ratio. The worst scan maximizes this ratio with the applicable protocol limits. All thresholds are inclusive on unrounded errors.

| Metric | Pooled ceiling | Dev 1 | Dev 2 | Unseen 1 | Unseen 2 |
|---|---:|---:|---:|---:|---:|''']
for k in keys:
    lines.append(f"| `{k}` | {cap['LIMITS_MEAN'][k]} | "+' | '.join(margins(tag,k) for tag in main)+' |')
lines.append('''
### Resource and integration checks

| Run | Passed | Reward | Verifier seconds | Timeout ratio | Combined GiB | Worker / evaluator CUDA GiB |
|---|---:|---:|---:|---:|---:|---:|''')
for tag,d in [(tag,runs[tag]) for tag in main+extra]+[('Harbor oracle',h['oracle']),('Harbor nop',h['nop'])]:
    b=rr(d)
    lines.append(f"| {tag} | {d['counts']['pass']}/19 | {d['reward']} | {d['elapsed_sec']:.2f} | {1200/d['elapsed_sec']:.2f}× | {b['combined_mem_gib']:.3f} | {b['worker_peak_cuda_gib']:.3f} / {b['eval_peak_cuda_gib']:.3f} |")
lines.append(f'''
The verification timeout is 1,200 seconds. The per-scan cap remains 180 seconds. The timing column uses the verifier's own elapsed time and excludes container startup. The primary Docker runs overlapped with other verification jobs. The 120-second authoring target was exceeded in {sum(runs[tag]['elapsed_sec']>120 for tag in main)} of the first four runs. The `isolated.sh` follow-up ran after all of this task's other GPU jobs ended. On the same independent seeds, it took {runs['unseen3']['elapsed_sec']:.2f} seconds. It passed both sets of limits with margins of {min(v for g in ['worst_scan_margins_pct','pooled_margins_pct'] for v in m(runs['unseen3'])[g].values()):.2f}% to {max(v for g in ['worst_scan_margins_pct','pooled_margins_pct'] for v in m(runs['unseen3'])[g].values()):.2f}%. Other users can still share the host and device. Resource figures use the published worker RSS plus larger CUDA peak convention.

| Hard check across the four Docker runs | Observed | Requirement |
|---|---:|---:|
| Clinical scans passing | 48/48 | 48/48 |
| Native CUDA renders with a Jacobian per scan | {bounds('raster_deform_jac_cuda_calls')} | ≥1 with finite nonzero dynamic backward |
| Nonidentity renders per scan | {bounds('raster_deform_jac_nonidentity_calls')} | ≥1 |
| Splats per scan | {bounds('n_gaussians')} | 100–8000 |
| Folded fraction | 0 | 0 |
| Determinant range | {min(s['det_min_all'] for s in all_scans):.6g} to {maximum('det_max_all'):.6g} | 0.30–2.50 |
| Max gauge drift in mm | {maximum('gauge_max_mm'):.5g} | ≤0.25 |
| Max FD relative error | {maximum('fd_rel_err'):.5g} | ≤0.005 |
| Max mixed query difference | {maximum('mixed_query_max_abs'):.5g} | ≤1e-5 |
| Zero-lattice maximum residual | {max(maximum('zero_disp_max'),maximum('zero_k_max')):.5g} | ≤1e-5 |
| Offline versus live panel and displacement | {max(maximum('panel_mono_diff'),maximum('panel_shift_diff')):.5g} | ≤1e-5 |
| Repeat panel and displacement | {max(repsum('rep_mono_diff'),repsum('rep_shift_diff')):.5g} | ≤1e-5 |
| Repeat mean displacement change | {repsum('mean_disp_change_world'):.5g} | ≤0.008 |
| Repeat mean determinant change | {repsum('mean_det_change'):.5g} | ≤0.012 |
| Repeat full-volume RMSE ×1000 | {repsum('full_vol_rmse_e3_t037'):.5g} | ≤0.65 |
| Longest initial CLI call in seconds | {maximum('cli_elapsed_sec'):.4g} | ≤180 |

Discrete checks are all-or-nothing. Each oracle run passed the float64 reference, CUDA autograd, model integration, live isolation, independent reconstruction and repeat tests. See the first four cases in each result for the gradient norms, opacity errors and directional derivative residuals. CUDA reductions can change low-order digits. Determinism is measured by the public physical tolerances and repeated verdicts.

## Discrimination

| Control | Cases passed | Reward | Failed clinical scans | Failed families of six | Scans failing ≥2 scores |
|---|---:|---:|---:|---:|---:|''')
for tag,label in zip(wrong,labels):
    d=runs[tag]
    failed=[c for c in scans(d) if not c['passed']]
    lines.append(f"| {label} (`{tag}`) | {d['counts']['pass']}/19 | {d['reward']} | {len(failed)} | {len(set(c['family'] for c in failed))} | {multi(d)} |")
lines.append('''
The bypass uses actual live calibration, independent ramp-filtered backprojection, and interpolated centroid translation. The missing native Jacobian and FFD calls are detected. The static control uses optical least squares and a single-stage detector correction. The archived winner fails the transport integration test and the live limit on all 12 scans. This happens before any withheld acquisition can reach the CLI. Its three original source hashes were checked against the archive.

The joint harmonic control uses exactly the same new live interface, differentiable FFD and mass-conserving render and query integration as the oracle. It samples 2,200 splats from a 28³ ramp reconstruction, fits static structure for 150 updates, then fits both motion factors and all Gaussian parameters for 440 joint updates with Huber fidelity, temporal acceleration, spatial smoothness and determinant penalties. Its independently initialized sine and cosine coefficients are trainable. This control exercises the full numerical pipeline on every scan.

| Metric | Joint control mean | Ceiling | Failed scans |
|---|---:|---:|---|''')
for k in keys:
    misses=', '.join(f"{i+1:02d}" for i,v in enumerate(failed_axes(strong)) if k in v)
    lines.append(f"| `{k}` | {m(strong)['pooled_means'][k]:.7g} | {cap['LIMITS_MEAN'][k]} | {misses or 'None'} |")
b=runs['bstrong']
prev=stats.mean(c['metrics']['preview_peak5'] for c in scans(b))
assert all(math.isclose(float(line.split()[-1]),c['metrics']['preview_peak5'],abs_tol=1e-10) for line,c in zip([line for line in Path('cross.log').read_text().splitlines() if line.startswith('B-live')],scans(b),strict=True))
assert prev>cap['LIMITS_MEAN']['preview_peak5']
lines.append(f'''
The additional independent control pairs the original FDK, optical-flow SVD, rank-three fit and Bernstein bounds with Role B's detector and mass transport implementation. Its full live mean of {prev:.8f} exceeds {cap['LIMITS_MEAN']['preview_peak5']}. The displaced-panel live error of 0.00917409 exceeded 0.009. This local failure and the pooled preview failure are reproducible independently of the runtime of its reconstruction. This additional run began before the last two rounds of offline limit changes. `comparison.py` checks the original Docker receipt, unchanged online gate and evaluator source outside the constants. It reapplies all final limits to the available measurements and checks each verdict. All five primary controls used the final scoring rules. The first independent run and harmonic control used an image whose only changed file was the public contract. The anonymity edit reworded lines 4, 6, 8, 24 and 80 without changing any equation, score, threshold or code. The pre-edit manifest and image ID are in `wording/`. All other primary controls used the rebuilt image. The archived approach remains competitive on several image axes. The enhanced control fails the live gate, so its complete pooled imaging scores cannot be inferred from this run. Replacing its detector with a stronger implementation is a plausible avenue for future solvers. The discrimination evidence does not establish a zero solve probability for frontier agents.

## Evidence

`a-controls/r3` holds the release hashes, control installers, calibration and validation seeds, images' IDs, individual outputs, native Harbor jobs, and independent checks. `verify.py` compares every unrounded margin, all 48 metric/protocol combinations, frozen hashes and archive identity. The public handoff lists all 56 public files. The build context has one smoke scan, no solution, verifier, controls or private provenance. The Docker base, root user, GPU reservation and two-CPU constraints are unchanged. `PROVENANCE.md` records paper mappings and benchmark extensions privately.
''')
out='\n'.join(lines)
Path('report-preview.md').write_text(out)
status=dict(status='ready_for_b',round=3,task_id=a.resolve().name,subdomain='T02_BIIP_TECH',stack='imaging-gpu',
gpu_required=True,repo_url='https://github.com/yuliang-huang/digs',commit_sha='575539cdb5b36592a2f1a26dceabebb723b02996',
real_system_mechanisms=['Causal nonlinear detector inversion and live denoising','Scan-derived continuous low-rank cubic FFD and analytical derivatives','Mass-conserving CUDA Gaussian rasterization and voxelization','Independent material transport and cone-beam ray integration'],
wrong_controls_failed=len(wrong),strong_baseline_failed_regimes=multi(strong),harbor_oracle_reward=1.0,harbor_nop_reward=0.0,
oracle_verify_sec=h['oracle']['elapsed_sec'],docker_verification={tag:dict(seconds=runs[tag]['elapsed_sec'],reward=runs[tag]['reward'],pooled=m(runs[tag])['pooled_margins_pct'],worst=m(runs[tag])['worst_scan_margins_pct']) for tag in main+extra},evidence='a-controls/r3')
Path('status-preview.json').write_text(json.dumps(status,indent=2)+'\n')
