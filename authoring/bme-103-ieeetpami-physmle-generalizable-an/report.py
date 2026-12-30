from pathlib import Path
import json,re,ast,subprocess
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
runs=root/'runs'
seed=json.loads((root/'seed_spec.json').read_text())
judge=(task/'tests/judge.py').read_text()
pool,local,peak=[ast.literal_eval(re.search(r'^'+s+r' = np.array\((.+)\)',judge,re.M)[1]) for s in ['POOL','LOCAL','PEAK']]
names=list(ast.literal_eval(re.search(r'DOMAINS = (\{.*?\n\})',(task/'tests/phantom.py').read_text(),re.S)[1]))
variants=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','oracle1','oracle2']
data={}
stats={}
for v in variants:
    lines=(runs/(v+'.log')).read_text().splitlines()
    stats[v]=dict(line.split('=',1) for line in lines[-3:])
    assert stats[v]['reward']==('1.0' if v.startswith('oracle') else '0.0')
    data[v]=next((json.loads(line) for line in lines if line.startswith('{"regimes":')),None)
    if data[v] is None:assert 'NotImplementedError: spatial reconstruction' in lines
o=data['oracle1']
assert o==data['oracle2'] and o['passed']
strong=data[variants[3]]
axes=['Waveform','Optical','Crest','HR','RR','SpO2']
def worst(d,k):
    return list(map(max,zip(*d[k])))
def failures(x,limits):
    return [a for a,i,j in zip(axes[-len(limits):],x,limits) if i>j]
def perreg(d):
    return [failures(x,local) for x in d['regimes']]
nfail=sum(len(e)>=2 for e in perreg(strong))
assert nfail>=4
img=subprocess.check_output(['docker','image','inspect','bmebench-a-'+root.name+':dev','--format','{{.Id}}'],text=True).strip()
secs=max(int(stats[v]['verify_ns']) for v in variants[-2:])/1e9
mem=max(int(stats[v]['peak_bytes']) for v in variants)/2**20
ablation=float((runs/'ablation.log').read_text().split()[-1])
lines=[]
def add(s=''):lines.append(s)
add(f"""# Round 0 engineering report

## Scope and fit

A CPU inference benchmark on the authorized ARM64 image. The seed's GPU flag was provisional. The actual measurement problem fits comfortably in the CPU budget. The distributed task uses no compose override, external data, downloads or checkpoint optimization. This is a controlled optical phantom with known cardiac, respiratory and saturation clocks. It does not replicate the paper's patient experiments, assess diagnostic performance or establish the outcome of a frontier-agent trial.

The private source map is in PROVENANCE.md. The original Git tree was only read. The image uses the original LoRALinear factor product, MLoraLinear query-controlled element gates and residual forward loop on every frame and facial region. Rank-one factory coefficients remove reference-channel leakage with low-level camera state. A separate scoring process uses the upstream P_loss3 waveform objective. The calibrated prefix, driver and waveform criterion are digest-checked before use. Solver extensions run inside the original gated layer and signal utility module. The grader supplies only sensor inputs through a separate worker. Ground truth comes from latent physical signals before corruption. The smoke test exercises just one simple packet.

The release's large training run is outside scope. Fixed factory calibration substitutes for learned projection parameters. This tests the gated inference operator, spatial consistency, pulse timing, respiratory modulation and color-ratio priors without stochastic convergence. In a diagnostic ablation on replicate zero in all 12 regimes, retaining only the base projection during measurement increased mean optical error to {ablation:.6f} against the pooled limit of {pool[1]}. Synthesis remained unchanged. See ablate.py and runs/ablation.log.

## Coupled inverse problem

Sixty 60-second RGB maps at 30 Hz contain 25 registered regions each. Sensor simulation combines substrate variation, gain drift, affine colored illumination, local shading, bursts of tracking contamination, heteroscedastic noise and query-dependent reference leakage. Hidden clocks drive asymmetric pulses with harmonics, both respiratory phase and amplitude modulation, and changing saturation. Labels use fractional crests and three distinct averaging horizons. All randomness is seeded. Each acquisition has its own sensitivity field and oxygen anchors.

The reference fits two chromatic contrasts with spatial nuisance terms and robust regional weights. It estimates an errors-in-variables color ratio and uses marginal precision to combine channels. A tracked carrier and moving harmonic fits bridge brief contamination. The reconstructed trace supplies subframe beat times, an interpolated cardiac clock, two respiratory phase estimates and calibrated saturation. Over-smoothing affects pulse contours and amplitude modulation. Residual artifacts perturb crest timing, oxygen ratios and the inferred breathing clock. The evaluator checks physical units before assessing six pooled errors, six worst-regime means and three worst-center errors.

## Role B repair and regression

The old positivity condition allowed pulse scaling to be canceled exactly by illumination and local shading. The acquisition now requires a nonzero minimum response on the entire two-dimensional reference subspace. Orthogonal coordinates are red and √5 times blue. Removing row gray offsets commutes with removing the spatial plane because these act on different dimensions. The smallest singular value of the resulting two-column operator divided by √m gives the stated distance bound simultaneously for all color ratios and all differences of references. The verifier checks every distinct regular-frame mask as well as the full grid. Disturbances are stochastic with explicit amplitude, RMS and dropout limits. This is a fixed-sample guarantee, with no claim of exact inversion under arbitrary corruption.

Run ./sample.sh for the private Docker regression in audit.py and runs/sample.log. The reported counterexample has normalized minimum response below 1e−15. Across all 60 draws the smallest full and regular responses were 0.085400 and 0.056678 against floors of 0.08 and 0.05. Maximum affected fraction was 27.56%, with at most 126 nonregular frames, longest run 42 and minimum 3 usable regions. Maximum absolute drift was 0.1840. Maximum shading leakage and noise RMS relative to blue RMS were 0.06686 and 0.54401. The audit recomputed the coherent error from actual camera outputs using a joint affine and gray design, agreeing within 1e−12. Its magnitude was at most 0.025813. For the same mask, changing the target scale to 1.5 changes signed coherent error c to (c−0.5)/1.5, outside ±0.03 on every record. No packet, target, random draw, oracle method or scoring limit needed adjustment.

## Mechanical gate

Image `{img}`. Run `./gate.sh {' '.join(variants)}` here. It builds from the public context and launches six separate disposable containers with two CPUs, networking disabled, a 3 GiB memory and swap ceiling, and read-only test and solution mounts. Each applies the selected patch to a fresh workspace and invokes /tests/test.sh. Timing includes the full verifier and its worker. Peak is the container cgroup memory. No GPU was requested. The exact metric JSON is identical across the two clean passes. Both also passed the repeated-packet equality check. The final smoke passed. These are direct Docker runs of the Harbor scripts.

| Implementation | Reward | Status | Seconds | Peak MiB | Pooled axes over | Regimes over ≥2 mean limits |
|---|---:|---|---:|---:|---:|---:|""")
for v in variants:
    d=data[v]
    s=stats[v]
    add(f"| {v} | {s['reward']} | {'PASS' if s['reward']=='1.0' else 'FAIL'} | {int(s['verify_ns'])/1e9:.4f} | {int(s['peak_bytes'])/2**20:.2f} | {len(failures(d['pooled'],pool)) if d else 'no output'} | {sum(len(x)>=2 for x in perreg(d)) if d else 'no output'} |")
add(f"""
The slowest reference verification took {secs:.4f} seconds. The 600 s Harbor allowance gives {600/secs:.1f}× headroom and the 570 s inner timeout gives {570/secs:.1f}×. All runs stayed at or below {mem:.2f} MiB with zero GPU allocation. Logs are in runs/.

The untouched and standalone controls stop at the required spatial reconstruction call. The standalone module independently estimates pulse, rates and saturation but does not extend either required upstream module. The static implementation projects out planar nuisance independently by color and uses fixed filters, local FFT, a clip-wide interval spectrum and a fixed oxygen estimate. It completes the suite. The competent baseline uses whitened joint spatial regression with seven robust iterations, persistent quality weights, covariance-aware spectral fusion, adaptive zero-phase filtering, subframe crests, monotone clock interpolation, detrended dual-modulation spectra and local calibrated saturation. It completes all 60 records and the repeat without a schema or range error.

## Numerical margins

For each lower-is-better limit L and observed error E, the margin is 100(L−E)/L. The last column gives 100(L−E)/E, also checked against the requested interval. No margin is assigned to a discrete pass condition.

| Lock | Axis | E | L | Margin | Relative to E |
|---|---|---:|---:|---:|---:|""")
for kind,values,limits in [('Pool',o['pooled'],pool),('Worst regime',worst(o,'regimes'),local),('Worst center',worst(o,'maxima'),peak)]:
    for a,v,l in zip(axes[-len(limits):],values,limits):
        m,n=100*(l-v)/l,100*(l-v)/v
        assert 15<=m<=24 and 15<=n<=24
        add(f'| {kind} | {a} | {v:.8f} | {l} | {m:.2f}% | {n:.2f}% |')
add("""
| Hard checks | Both clean passes |
|---|---|
| Protected code and two-stage dispatch | pass |
| Float64, shapes, finite outputs | 60/60 |
| Green variance and full RGB amplitude | 60/60 |
| Event count, ordering, spacing, span and interior coverage | 60/60 |
| All three track ranges and absolute center limits | 1,260/1,260 centers |
| Repeat equality | 5/5 arrays per run |
| Regime means and pooled means | 72/72 and 6/6 |

## Discrimination

| Pooled error | Static | Competent | Reference | Limit |
|---|---:|---:|---:|---:|""")
for a,b,c,d,e in zip(axes,data[variants[2]]['pooled'],strong['pooled'],o['pooled'],pool):
    add(f'| {a} | {b:.7f} | {c:.7f} | {d:.7f} | {e} |')
add(f"""
The competent control breaches at least two regime-mean axes in {nfail} regimes, independently of the additional center guards. All regime means and maxima are retained at full precision in its log.

| Regime | Mean limits missed | Point limits missed |
|---|---|---|""")
for name,errors,guard in zip(names,perreg(strong),strong['maxima']):
    add(f"| {name} | {', '.join(errors) or 'none'} | {', '.join(failures(guard,peak)) or 'none'} |")
(root/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=root.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Gated low-rank optical calibration','Spatial RGB pulse reconstruction','Subframe systolic timing and HR','Respiratory pulse modulation','Calibrated red-to-blue oxygen measurement'],wrong_controls_failed=4,strong_baseline_failed_regimes=nfail)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
