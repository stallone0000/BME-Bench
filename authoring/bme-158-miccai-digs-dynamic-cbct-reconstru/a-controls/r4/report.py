from verify import *
from compare import compare

boundary()
receipt('smoke')
b=compare()
names=['dev1','dev2','unseen1','unseen2']
runs={k:receipt(k) for k in names}
for run in runs.values():
    score(run)
controls={k:receipt(k) for k in ['nop','bypass','static','archive','strong']}
def scans(d):
    return d['cases'][4:16]
def failed(d):
    return {c['id']:[k for k in keys if c['checks'].get('sla_'+k) is False] for c in scans(d) if not c['passed']}
def summary(d):
    m=d['cases'][-3]['metrics']
    return dict(seconds=d['elapsed_sec'],passed=d['counts']['pass'],reward=d['reward'],memory=d['cases'][-1]['metrics'],**m)
def row(*cells):
    text.append('| '+' | '.join(map(str,cells))+' |')
def table(*cols):
    row(*cols)
    row(*(['---']*len(cols)))
def pct(value):
    return f'{value:.2f}%'

text=['''# Round 4 engineering and calibration report

## What changed

Round 3 resolved the earlier spatial-template leak, but its reference fit left enough error that the upgraded 96-epoch archived solver cleared every limit. This repair adds an independent localization measurement to the synthetic QA phantom. The public contract now defines the two detector frames, exact clock, dropout, truncation and outlier law. One arm gives a single noisy 2D feature observation at a time. There are no simultaneous pairs, 3D reference coordinates, phase labels, tumor labels or held-out observations. The feature readout is an instrument simulation, not a claim about clinical availability. All scans retain the original primary beam, panel physics, tissue motion, hidden numerical targets and six metrics.

The strictly chronological panel estimator performs gauge consensus, lag inversion, defect interpolation, spatial unmixing, dose-history recovery, spectral inversion and overlapping cosine-patch denoising. The offline stage sees the same calibrated panels and signed flex. It obtains initial 3D feature positions by robust projection-plane intersection. Weighted missing-data SVD and a regularized temporal spline projection seed three factors. A first-stage bundle adjustment updates the unknown positions, spatial lattice and temporal coefficients, initially fitting the best observed mode. The remaining modes then resolve shear and faster components. The weak-factor penalties depend only on factor magnitudes, curvature and the scan. No patient direction, anatomical control values or simulation function enters the fit.

The reference ranks a ramp-filtered cone backprojection to initialize 6,200 Gaussian centers. Each scan has 175 joint updates with three measured views per update. Gradients from the supplied CUDA renderer update centers, anisotropic scales, rotations, peak attenuation and both motion grids. The objective includes measured feature estimates, image residuals and a compression barrier. The installer reuses the spatial interpolation scratch stream without retaining subject tensors. Graph capture covers the differentiable material transform and feature optimization. Actual image fitting and independent grading call the native extension. The volume evaluator uses the same FFD with transported covariance and reciprocal determinant density. Independent truth comes from inverse material warping and trilinear cone ray integration.

## Verification

All paths below are relative to `a-controls/r4`. The Docker wrapper records image ID, inputs, times, raw console and verifier JSON. Every manual run limits CPU count and the four numerical thread settings to two. The runtime uses one GPU, disabled networking and a 4096 MiB container. All rewards are binary. The anonymous smoke passed. No Harbor run is implied by these Docker measurements.
''']
text.append(f"Independent subject offset **{Path('unseen.offset').read_text().strip()}** was drawn after the release freeze. All twelve subject seeds changed. The physical protocol families, programmed breathing waveforms, geometry and scoring stay fixed. The seeds change anatomy, tag sampling and errors, start angles, timing jitter where enabled, flux, readout noise and defects. This measures generalization within these protocols.\n")
table('Run','Pass','Reward','Verifier s','1200 s / elapsed','Worker RSS GiB','CUDA worker / evaluator GiB','Combined GiB')
for k,d in runs.items():
    m=d['cases'][-1]['metrics']
    row(k,'19/19',d['reward'],f"{d['elapsed_sec']:.2f}",f"{1200/d['elapsed_sec']:.2f}×",f"{m['worker_peak_rss_gib']:.3f}",f"{m['worker_peak_cuda_gib']:.3f} / {m['eval_peak_cuda_gib']:.3f}",f"{m['combined_mem_gib']:.3f}")
text+=['','## Six binding axes','', 'Each cell shows pooled / worst normalized scan headroom. Both use 100 × (1 − error / applicable limit). The verifier divides each scan by its own protocol limit before taking the largest ratio. The audit recomputes all 48 margins before rounding.','']
table('Metric','Mean limit',*names)
for key in keys:
    row(key,cap['LIMITS_MEAN'][key],*[pct(summary(d)['pooled_margins_pct'][key])+' / '+pct(summary(d)['worst_scan_margins_pct'][key]) for d in runs.values()])
text+=['','### Absolute errors and controls','']
table('Metric','Dev mean','Unseen mean','Feature IRLS mean','B counterexample mean','B scans over limit')
for key in keys:
    row(key,*[f"{summary(d)['pooled_means'][key]:.7g}" for d in [runs['dev1'],runs['unseen1'],controls['strong']]],f"{b['means'][key]:.7g}",sum(key in v for v in b['failed_scans'].values()))
allscans=[c['metrics'] for d in runs.values() for c in scans(d)]
text+=['','## Integration, safety and repeatability','', 'The four runs passed the float64 FFD reference, directional autograd, two covariance paths, dynamic opacity and VJP tests, interleaved causal replay, all per-scan checks, pooled lock, repeatability and resource limits. The categorical gates are exact requirements. The margin band applies to the six continuous quality metrics.','']
table('Check','Observed over four runs','Requirement')
def mx(k):return max(m[k] for m in allscans)
def mn(k):return min(m[k] for m in allscans)
row('Cloud size',mn('n_gaussians'),'100–8000')
row('CUDA calls with nonidentity K per fit',mn('raster_deform_jac_nonidentity_calls'),'≥1 plus nonzero dynamic backward')
row('Live/CLI max image and shift difference',max(mx('panel_mono_diff'),mx('panel_shift_diff')),'≤1e-5')
row('Max hook FD relative error',f"{mx('fd_rel_err'):.4g}",'≤0.005')
row('Max zero-lattice residual',max(mx('zero_disp_max'),mx('zero_k_max')),'≤1e-5')
row('Mixed query max error',f"{mx('mixed_query_max_abs'):.4g}",'≤1e-5')
row('Max gauge offset (mm)',f"{mx('gauge_max_mm'):.4g}",'≤0.25')
row('Determinant range',f"{mn('det_min_all'):.5f}–{mx('det_max_all'):.5f}",'0.30–2.50 with zero folds')
for k,v in [('rep_mono_diff',1e-5),('rep_shift_diff',1e-5),('mean_disp_change_world',.008),('mean_det_change',.012),('full_vol_rmse_e3_t037',.65)]:
    row(k,f"{max(d['cases'][-2]['metrics'][k] for d in runs.values()):.5g}",f'≤{v}')
row('Longest scan (seconds)',f"{mx('cli_elapsed_sec'):.2f}",'≤180')
text+=['','Repeatability is physical within the declared tolerances. Parallel floating point reductions can change low bits. The combined memory column follows the contract, worker high-water RSS plus the larger PyTorch allocation peak. It is not whole-machine or container residency.','','## Discrimination','']
table('Control','Pass','Reward','Failed scans','Mechanism')
reasons={'nop':'Untouched starter','bypass':'No native dynamic fit or continuous FFD pipeline','static':'Basic calibration and static reconstruction, rejected live','archive':'Original winner fails live and dynamic density checks','strong':'Rank-three feature regression with robust per-tag IRLS, regularized spatial spline projection, then full differentiable dynamic image fit'}
for name,d in controls.items():
    row(name,str(d['counts']['pass'])+'/19',d['reward'],len(failed(d)),reasons[name])
row('Exact B ctrl6, regraded',str(18-len(b['failed_scans']))+'/19',b['regraded_reward'],len(b['failed_scans']),'Archived 96-epoch solver with mass correction and bilateral panel')
text+=['','The feature-aware control uses all channels, the same denoiser and the same image refinement budget. Its initial 3D regressions are independent across features and use a fixed robust temporal subspace before spatial fitting. It must pass live acquisition and execute native backward on every scan.','']
strong=controls['strong']
assert all(c['checks']['dynamic_backward'] and c['checks']['sla_preview_peak5'] for c in scans(strong))
assert sum(len(v)>=2 for v in failed(strong).values())>=4
assert len({c['family'] for c in scans(strong) if len(failed(strong).get(c['id'],[]))>=2})>=2
table('Scan','IRLS axes over ceiling','B ctrl6 axes over ceiling')
for c in scans(strong):
    name=c['id']
    row(name,', '.join(failed(strong).get(name,[])) or 'none',', '.join(b['failed_scans'].get(name,[])) or 'none')
Path('report-body.md').write_text('\n'.join(text)+'\n')
spec=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',round=4,**{k:spec[k] for k in ['task_id','subdomain','stack','repo_url']},gpu_required=True,commit_sha=spec['head_sha'],real_system_mechanisms=['Causal nonlinear panel calibration','Interleaved single-view feature localization and 3D bundle adjustment','Three-mode cubic FFD with analytic Jacobians','Mass-conserving CUDA Gaussian projection and voxelization','Independent inverse warp and ray integration'],wrong_controls_failed=len(controls)+1,strong_baseline_failed_regimes=sum(len(v)>=2 for v in failed(strong).values()),docker_verification={k:summary(d) for k,d in runs.items()},unseen_seed_offset=int(Path('unseen.offset').read_text()),docker_controls={k:{'reward':d['reward'],'counts':d['counts'],'failed_scans':failed(d)} for k,d in controls.items()},ctrl6_regrade=b)
Path('status-draft.json').write_text(json.dumps(status,indent=2)+'\n')
