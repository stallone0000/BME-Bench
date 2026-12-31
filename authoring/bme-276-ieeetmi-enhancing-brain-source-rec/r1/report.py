from pathlib import Path
import json
r=Path(__file__).resolve().parent
a=r.parent
f=r/'final'
e=json.loads((f/'evidence.json').read_text())
runs=['dev1','dev2','validation1','validation2']
controls=['r0_winner','strong_competent_baseline','joint_pca','decoupled_or_static','standalone_bypass','nop']
def metrics(row):
    return ' / '.join(f'{x:.6f}' for x in row.values())
def fmt(xs):
    return ' / '.join(f'{x:.2f}' for x in xs)
def table(row):
    return '| '+' | '.join(str(col) for col in row)+' |\n'
def scope(name):return 'pooled_eight_session_sla' if name=='pooled' else name+'_limits'
s="""# Role A verification report for Round 1

**Decision** — Ready for independent Role B review. This single T07_NRE neuro-signal task evaluates a CPU-only, offline EEG inverse on synthetic observations from two anatomical BEM geometries. The prior Role B and C reviews refer to Round 0. No new Harbor solver trial is claimed here.

## What changed

The earlier winner inverted the nominal image, fitted a robust multiscale patch model and estimated one gain vector and one conductivity mix over independent events. A single calibration now conflates two instrumentation states. Reference voltage enters before amplification and shares the uncertain gain vector. Cable pickup enters after amplification with a separate signed spatial pattern. Both coherent disturbances have fresh random coefficients on every response. The change affects both the pattern and the gain vector at one unmarked boundary. The background noise profile stays fixed. The solver sees neither the boundary nor the shared parameters. Sensor dropout, contact transients, shifted source extent and conductivity uncertainty remain.

The input path, method signatures and immutable starter regions are unchanged. The private numerical assets retain 599 and 531 active sites on 14 mm lattices and two conductivity solutions per head. The upstream checkout at 4545f5f50ab4e74ed6a87ea297cb952b88c0aead supplied the lead fields, block eLORETA inverse, volume masking and attention primitive. A fresh Docker extraction from the checkout matched all six arrays exactly. See r1/final/provenance.log, PROVENANCE.md and extract.py. The acquisition stressors and acceptance levels are benchmark choices. There are no patient data or clinical performance claims.

## Reference implementation

The conditioning stage recovers the sensor coordinates from the image and projects normalized masked three-dimensional patches through both endpoint fields. The spatial stage uses neural field covariance to find pickup in contrasts with low expected neural power. It compares endpoint modes to locate the discontinuity. Within each segment, it estimates an interference subspace and uses robust conditional sensor residuals to screen local faults. A multiscale search fits three moment components plus two nuisance amplitudes. It profiles out these local parameters before updating channel gain, cable loading and conductivity with gauge constraints. Each segment obtains its own estimate of the fixed conductivity. A learned width prior and QKVAttention pool candidate signed maps before the fixed volume gather.

Suppressing coherent interference risks removing neural signal. Narrowing the spatial estimate can improve peak strength while increasing transport and current error. Strong residual fitting can absorb contact artifacts and rotate the inferred moments. Direction preserves sign and the clean-field score excludes gain and interference. Each endpoint has an independent pooled limit stricter than the mean of its four regime limits. Both locks use the same physical units and unrounded errors. The recording is available offline. The resource constraint is enforced by the worker and grader timeouts, peak RSS check and container limits.

## Docker evidence

The image is `bmebench-a-bme-276-ieeetmi-enhancing-brain-source-rec:r1` on linux/arm64. The private runner uses automatic removal, two CPUs, four 2-thread settings, no network, a 4 GiB container and an exit cleanup trap. The verifier checks both submitted suffixes and fixed prefixes, the isolated two-file import, pipeline calls and pass-throughs, CPU finite tensors, gathered map norms, the first recording repeated after the other seven, and peak memory. Each suite scores 5,120 events and repeats 640 for determinism. All four solution runs returned 1.0 with 20/20 checks and zero repeat difference. Both runs of each seed matched exactly at the session metric level.

| Suite | Grader s | Worker s | Combined peak MiB | Smallest time factor | Margin range % |
|---|---:|---:|---:|---:|---:|
"""
for run in runs:
    x=e[run]
    m=sum(x['margins'].values(),[])
    z=x['summary']
    s+=table([run,z['total_wall_sec'],z['worker_wall_sec'],z['combined_rss_mib'],f"{min(510/z['worker_wall_sec'],560/z['total_wall_sec']):.2f}×",f'{min(m):.2f}–{max(m):.2f}'])
s+="""
Time factor is the smaller of 510 s divided by worker time and 560 s divided by grader time. The outer verifier has 600 s. Peak RSS has a 3072 MiB ceiling. Scores and margins below follow current, direction, transport in mm, peak and field order. Margins are 100 × (1 − score / limit).

| Suite | Scope | Errors | Margins % |
|---|---|---|---|
"""
for run in ['dev1','validation1']:
    for name,margin in e[run]['margins'].items():
        s+=table([run,name,metrics(e[run]['metrics'][scope(name)]),fmt(margin)])
s+="""
Development master 219113507 and final validation master 795457512 use identical tests except for the random draw. The first validation draw became calibration data after exposing a 26.33% margin. The revised threshold was frozen before drawing the final validation seed. See CALIBRATION.md for the complete sequence.

## Discrimination

| Control | Reward | Failed regimes | Failed pooled axes | Pooled errors | Grader s |
|---|---:|---:|---:|---|---:|
"""
for name in controls:
    x=e[name]
    errors=x['metrics'].get(scope('pooled'))
    nfail=sum(k.endswith('_limits') for k in x['failures'])
    npooled=sum(v<0 for v in next(c['detail']['headroom_pct'] for c in json.loads((f/name/'results.json').read_text())['cases'] if c['name']==scope('pooled')).values()) if errors else '—'
    s+=table([name,'0.0',nfail if errors else '—',npooled,metrics(errors) if errors else '—',x['summary'].get('total_wall_sec',x['summary'].get('wall_sec'))])
s+="""
* `r0_winner` replays all recorded module edits against the archived starters. The original job stored a trajectory, so the final files were reconstructed from its commands. The listing at index 57 matches. With the same two SHA-256 digests as the Round 1 replay, both passes over the first archived session reproduced all five recorded metrics at full precision. The archived job scored 1.0 across its full suite. In Round 1 the replay passed integrity, repeat, bounds and resource checks but failed every metric in each regime and pooled. See r1/checkwinner, r1/replay.log, r1/positive and r1/harbor-r0.json.
* `strong_competent_baseline` estimates the switch from the contrasting endpoint modes and a PCA loading per segment. It fits reference and cable amplitudes jointly with three signed moments, robustly rejects contacts, refines gain and conductivity, learns a width prior and pools spatial hypotheses. Fixing the independently estimated interference pattern retains neural leakage. It fails multiple axes in every regime.
* `joint_pca` goes further and updates the pickup loading and gains together using robust posterior-weighted two-regressor corrections. It retains the ordinary PCA initialization and estimates the electrode corrections without profiling five local coefficients. This early oracle candidate provides a second coupled baseline.
* `decoupled_or_static` uses the prior author solution with a norm guard. It retains robust gain and conductivity calibration and multiscale attention, treating all events as one instrumental state.
* `standalone_bypass` runs the full reference reconstruction behind a raw volume and noise pass-through. Its numerical scores match the reference. Only the two-stage check rejects it.
* `nop` retains both starters and fails the two static checks.

| Regime | Replayed winner errors | Strong baseline errors |
|---|---|---|
"""
for name in ('reference','pickup','contact','sparse'):
    s+=table([name]+[metrics(e[ctrl]['metrics'][scope(name)]) for ctrl in controls[:2]])
s+="""
## Handoff and limitations

See r1/README.md for reproduction, r1/final/ for Docker receipts and r1/evidence.py for the mechanical checks. PUBLIC-HANDOFF.md lists only public hashes and the blind handoff scope. The starter smoke checks tensor shape and finiteness only. The anonymous build context contains no assets or solution. Private tests preserve the required notices. The Round 1 verifier adapts the earlier grader and is provided for independent review. Results demonstrate finite-seed discrimination and reproducibility on the supplied anatomy. The interface checks cover plain pass-throughs and call wiring and do not establish arbitrary semantic use of intermediate features.
"""
(a/'A-REPORT.md').write_text(s)
state=json.loads((a/'A-STATUS.json').read_text())
state.update(status='ready_for_b',round=1,real_system_mechanisms=['anatomical BEM lead fields and volumetric eLORETA inverse','unmarked change in gains and coherent pickup','pre-gain reference, post-gain interference and transient contacts','joint calibration and signed multiscale spatial reconstruction'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,strong_baseline_multi_axis_failed_regimes=4,control_rewards={c:0.0 for c in controls},oracle_rewards={k:1.0 for k in runs},dev_seed=219113507,validation_seed=795457512,margin_percent_range=e['range'],minimum_runtime_factor=e['min_ratio'],maximum_combined_rss_mib=e['max_rss'],evidence='r1/final/evidence.json')
(a/'A-STATUS.json').write_text(json.dumps(state,indent=2)+'\n')
