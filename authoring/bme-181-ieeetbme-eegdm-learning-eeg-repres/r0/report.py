from pathlib import Path
import ast
import json
import re

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
limits=[ast.literal_eval(match) for match in re.findall(r'np.array\((\[.*?\])\)', (t/'tests/verify.py').read_text())[:2]]
kinds=['Voltage','Detail','Noise','Spectrum','Uncertainty','Timing']
def parse(name):
    vals={}
    for line in (a/'results'/(name+'.log')).read_text().splitlines():
        key,*fields=line.split() if line.split() else ['']
        if key=='regime':
            key=fields.pop(0)
        if key in ('pooled','peak','reward','peak_bytes','elapsed_ms') or key.isdigit():
            vals[key]=list(map(float,fields))
    return vals

def fails(x, lim):
    return [k for k,y,z in zip(kinds,x,lim) if y>z]

out=[]
def write(s=''):
    out.append(s)

write("""# Role A engineering report

## Scope and integration

T01_BSP, neuro-signal, CPU only. New task with no prior review reports. Stage 0 identified a runnable inference subsystem in the official source. The paper's generation objective is tested through conditional noise prediction, physical reconstruction and uncertainty on 200 Hz scalp recordings. This is a controlled reconstruction experiment with known forward statistics. It does not reproduce foundation pretraining or claim patient performance. See PROVENANCE.md for citation, code map and the research-use notice.

The frozen portions of model.py and gaussian_diffusion.py are extracted from upstream. The first performs segment-major patch stacking, row normalization and temporal IncrementalPCA on independent calibration, then inverse transforms the estimated and true target using the calibrated basis, zero intercept and 10 µV scale. The second retains the schedule arrays, q_sample, posterior and p_mean_variance with epsilon prediction, double schedule extraction, no clipping and fixed small transition variance. Estimated clean source covariances are separate outputs. The verifier imports hash-checked prefixes in its own process. Two persistent workers invoke the added class methods. Only calibration, observations and a 512-double code per patch cross the interfaces. The private reference uses 364 coefficients per patch. The solver gets no targets or fitted checkpoint. All work is synthetic and offline.

## Benchmark design

Each suite spans 576 distinct 30 s records, 17,280 patch times and 27,648,000 clean voltage samples. Independent calibration mixes chirped rhythms, focal transients and bursts. A common-average scalp projection, uncertain lead polarity and reference, timing offsets, view gains, structured losses, low-rank shared blink, mains, muscle and transient artifacts, and temporally correlated channel noise act on conditional observations. Renewal statistics couple the contact and neural sequences even on simultaneous changes. Independent latent corruption varies by record. The two polarity alternatives on one bank require evidence beyond a single patch.

The reference builds per-contact likelihoods from retained samples with exact irregular-gap innovations. It integrates the shared artifact via a small Cholesky system. Target evidence and conditional Gaussian moments are combined over the 400 joint label and remaining-length states. Sparse forward and backward sums give posterior moments, including lag-one cross terms and the joint remaining-length distribution. The variance response test changes only the noisy target and checks neighbor effects. The spectral objective favors retained power while squared error penalizes spurious power, the difference metric emphasizes rapid activity, and epsilon risk weights noise levels differently. Uncertainty penalizes both overconfidence and excess spread.

The twelve zero-based regimes emphasize, in order, moderate alpha with short slips, chirp with packet loss, strong positive correlation, high dropout with lead attenuation, negatively correlated noise with motion, long slips with contact loss, stronger focal activity at high rhythm frequency, severe erasure with weak focus, prominent motion and transients, correlated low-frequency interference with clock offset, high amplifier noise and attenuation, and combined drift, contact and motion. Actual parameter vectors are in tests/phantom.py.

## Validation

Build from the task root using `docker build -t bmebench-a-bme-181-ieeetbme-eegdm-learning-eeg-repres:dev environment`. The private gate script launches a fresh --rm network-disabled container with two CPUs, a 3 GiB memory limit and no GPU. It applies the selected control or solution, then invokes /tests/test.sh and reads the Harbor reward. The stress launch substitutes only the seed in the test entry script. The four runs below use the same fixed thresholds. Elapsed time covers the entire test script including interpreter startup, peak memory comes from the container cgroup. The supplied 600 s timeout is comfortably above four times the longest run.

Both untouched and solved smoke interfaces passed. An independent private dense check constructs observation covariances directly, enumerates all two-patch paths and compares the mean, covariance, lag and timing outputs. The maximum discrepancy across three trials was below 6e-12. See dense_check.py, crosscheck and results/dense.log.
""")
write(f"Dev seed 8142991. Independent seed {(a/'stress.seed').read_text().strip()} was drawn after calibration. Per-regime and pooled scores are identical between repetitions of each seed. The stress suite uses new draws under the same twelve mechanisms.\n")
runs=[parse('oracle.'+x) for x in ('dev1','dev2','stress1','stress2')]
write('| Run | Reward | Elapsed s | Timeout factor | Peak MiB |')
write('|---|---:|---:|---:|---:|')
for tag,r in zip(['Dev 1','Dev 2','Stress 1','Stress 2'],runs):
    assert r['reward']==[1.] and len(r['peak'])==6
    sec=r['elapsed_ms'][0]/1000
    assert sec<=120 and r['peak_bytes'][0]<3*2**30
    write(f"| {tag} | 1.0 | {sec:.3f} | {600/sec:.2f}× | {r['peak_bytes'][0]/2**20:.2f} |")
for one,two in (runs[:2],runs[2:]):
    for k in [str(i) for i in range(12)]+['pooled','peak']:
        assert one[k]==two[k]
write("""
## Dual limits

Headroom is 100 × (ceiling − score) / ceiling. Peak is the maximum of the twelve regime means for each loss. Values below are rounded for display. All limits bind inclusively.

| Lock | Loss | Ceiling | Dev | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for key,lim in zip(['pooled','peak'],limits):
    for label,x,y,z in zip(kinds,runs[0][key],runs[2][key],lim):
        m,n=100*(1-x/z),100*(1-y/z)
        assert 15<=m<=24 and 15<=n<=24
        write(f'| {key} | {label} | {z} | {x:.8g} | {m:.2f}% | {y:.8g} | {n:.2f}% |')
write("""
All four oracle trials passed the binary gates. Each trial passed all 12 regimes, all 576 primary predictions, and 72 two-sided sensitivity checks. Shape, dtype, finiteness, calibrated span, electrode sum, clock probability and countdown conservation, covariance symmetry, adjacent PSD and local plus neighbor susceptibility are hard checks with no discretionary margin. There is no time-based quality score.

## Negative controls

* nop leaves the workspace untouched. standalone_bypass prepares a complete working implementation in another directory, leaving the invoked classes untouched. Both fail the calibrated-span check on the first record.
* decoupled_or_static is a target-only Gaussian estimator with a marginal prior, closed-form posterior covariance and the unobserved clock law.
* strong_competent_baseline is a switching Wiener smoother. It uses the exact colored and gapped likelihood, common artifact integration, supplied montage and delay, both duration processes, the time-dependent unconditional source covariance obtained by marginalizing the joint chain, and smoothed contact probabilities with between-component covariance. It approximates the neural mixture by its matched Gaussian before conditioning.
* local_mixture retains every neural and contact component and exact per-patch evidence, and even gives the timing head full smoothing. Its waveform posterior uses each patch with the correct time-specific marginal state prior. This tests how much quality requires evidence across patch boundaries.

| Control | Reward | Pooled failures | Regimes failing ≥2 ceilings | Elapsed s |
|---|---:|---|---:|---:|""")
controls={}
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','local_mixture']:
    r=parse(name+'.dev')
    assert r['reward']==[0.]
    if 'pooled' in r:
        controls[name]=r
        ff=', '.join(fails(r['pooled'],limits[0]))
        count=sum(len(fails(r[str(i)],limits[1]))>=2 for i in range(12))
        if name=='strong_competent_baseline':
            strong=count
            assert strong>=4 and len(fails(r['pooled'],limits[0]))>=2
    else:
        ff='Hard gate'
        count='N/A'
    write(f"| {name} | 0.0 | {ff} | {count} | {r['elapsed_ms'][0]/1000:.3f} |")
write("""
| Pooled control results | Voltage | Detail | Noise | Spectrum | Uncertainty | Timing |
|---|---:|---:|---:|---:|---:|---:|""")
for name,r in controls.items():
    write('| '+name+' | '+' | '.join(map(str,r['pooled']))+' |')
write("""
| Regime | Switching Wiener failures | Patchwise mixture failures |
|---:|---|---|""")
for i in range(12):
    write('| '+str(i)+' | '+' | '.join(', '.join(fails(r[str(i)],limits[1])) or 'None' for r in list(controls.values())[1:])+' |')
write("""
Per-run logs in results/ contain the unrounded regime values. The gate demonstrates numerical discrimination against these controls. No live frontier-model trial was conducted.

## Contract and packaging audit

Checked zero-based patch and observation clocks, exclusive right boundary, time shifts, no inter-patch padding, validity after noise, shared nuisance order, flattening, old-label simultaneous renewals, terminal censoring, normalization and physical gain, exact perturbation scale, covariance orientation, positive-frequency bin endpoints, eigenvalue ties, regime averaging and inclusive thresholds. The single quiet smoke exercises the interfaces only. Public hashes and anonymity findings are in PUBLIC-HANDOFF.md. There is no compose file, install step, credential, network dependency or GPU allocation.
""")
(a/'A-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_b',task_id=a.name,subdomain='T01_BSP',stack='neuro-signal',
            gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
            real_system_mechanisms=['200 Hz EEG patch PCA and physical inverse transform','multiview conditional latent diffusion noise prediction','correlated artifact and uncertain montage inference','coupled neural and contact dwell smoothing','lagged source covariance and response consistency'],
            wrong_controls_failed=5,strong_baseline_failed_regimes=strong)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
