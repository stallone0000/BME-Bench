"""Build a handoff only from successful verifier and resource checks."""
from pathlib import Path
import ast
import json
import re

root = Path(__file__).resolve().parent
task = root.parents[1] / 'tasks' / root.name
spec = json.loads((root/'seed_spec.json').read_text())
ev = root/'evidence/repair'
code = (task/'tests/verify.py').read_text()
limits = [ast.literal_eval(re.search(k+r' = (\{[^}]*\})', code)[1])
          for k in ('POOLED_LIMITS', 'REGIME_LIMITS')]

def read(run):
    return json.loads((ev/(run+'.json')).read_text())

def values(result):
    m = result['metrics']
    return m['pooled'], {k:max(r[k] for r in m['regimes'].values()) for k in m['pooled']}

def show(row):
    return ', '.join(f'{x:.7f}' for x in row.values()) or 'No scored windows'

def failures(row, cap):
    return [k.title() for k,v in row.items() if v > cap[k]]

def timing(name):
    log = (ev/(name+'.log')).read_text()
    mins, seconds = re.search(r'real\s+(\d+)m([\d.]+)s', log).groups()
    return int(mins)*60+float(seconds), int(re.search(r'cgroup bytes (\d+)',log)[1])/2**20

runs = ['dev1','dev2','blind1','blind2']
for run in runs:
    result = read(run)
    assert result['reward'] == 1 and result['counts']['pass'] == 74
    assert timing(run)[0] <= 120 and timing(run)[1] < 3072
for prefix in ('dev','blind'):
    a,b = (read(prefix+i)['metrics'] for i in '12')
    assert a['pooled'] == b['pooled'] and a['regimes'] == b['regimes']
    assert len(a['regimes']) == 10 and len(a['pooled']) == 5
    if prefix == 'blind':
        assert all('MASTER_SEED = 1467954082' in (ev/f'{prefix}{i}.log').read_text() for i in '12')

report = """# Role A repair and Docker validation

## Scope and source integration

The retrospective review links delayed clinical feedback to optical waveforms within an admission. The study's wearable deployment and exact upstream operators are mapped in PROVENANCE.md. Motion transducers, loss intervals and physiological phantoms are synthetic extensions. No patient data, model weights, GPU or network are required.

The fixed worker calls link, PPGRecording.recover and beat_overlay.detect. The reference resolves revisions by event and field and calls the original clinical strata functions. The verifier checks the SHA-256 of audit.py and replay.py. It scores the submitted landmarks through Archive.window_median_beat, medoid_window and middle_beat. A displaced peak can change an 80-point normalized cycle, its window median and the actual recording selected to represent six events. The overlay uses that recording's central pulse and rate against each clean event. The separate executable control leaves the workspace entry points untouched and fails before it can supply a waveform.

## Repair

The initial six-mode delay projection, seventh harmonic and relative phase floor passed all 74 original checks. An additional calibration run still had R8 contour 0.011775 against 0.011. See original.json and initial/calibration.json in evidence/repair. A strong reflection could shift the frequency estimate to double the underlying rate. Overlapping pulse and contact components also biased the gain fit.

The final solver searches each of eleven delays by projecting the conditional residual onto six signed Legendre modes. It excludes curvature stencils crossing optical gaps and fits all five delayed products together at full resolution. The frequency estimate uses support at the fundamental and second harmonic. Seven harmonics retain low-rate closure detail. The algorithm feeds the coherent pulse back into the motion fit with a one-second taper at the ends, then interpolates only the remaining residual across losses on the original grid. The scale-relative phase floor and window scaling preserve small optical signals. The returned trace has unit population deviation.

"""
report += (ev/'scale.log').read_text().strip() + '. The private test spans factors 1e−8 through 1e9 and checks phase lock separately.\n'
report += """
## Calibration and independent replay

The development suite uses B's unchanged generator and master seed 749182635. Calibration used 103472925. The first validation seed 1808310467 had 25.28% worst timing margin under the intermediate limits. During calibration, one high-noise recording had a large residual after an incorrect conditional delay choice. The solver now jointly refits the five gain curves at each candidate lag when the relative residual exceeds 20%. The first validation seed is therefore treated as additional calibration. The subsequent 1358279931 validation run also passed, with 24.30% worst timing margin. That run informed a final adjustment of the common regime caps. These tests are retained as calibration in initial/ and validation/ under evidence/repair. The final validation seed was fixed before testing the revised limits on that seed.

All ten ceilings were tightened to target 20% binding margin. The event transport, test distribution, loss definitions and averaging hierarchy are unchanged. The public contract now documents the extra linkage and validity pass and worker deadlines. Invalid output during that pass now fails immediately. Interrupted linkage checks no longer report a successful match in the diagnostic text.

The held-out run uses 1467954082 (the first eight hex digits of the task ID SHA-256 interpreted as an integer) in a temporary copy of the generator. We changed the seed before any held-out measurements. Both suites were run twice in clean containers. All 55 unrounded means agreed exactly within each pair. Each run also replays an admission in a fresh process and checks identical groups, samples and landmarks.

Margin is 100 × (1 − loss / limit). For the common regime ceiling, the maximum of the ten means on each axis is binding. Every individual mean is available in the corresponding JSON.

|Lock|Loss|Limit|Development|Margin|Held out|Margin|
|---|---|---:|---:|---:|---:|---:|
"""
margins = []
for i, cap in enumerate(limits):
    for k,c in cap.items():
        a,b = [values(read(n))[i][k] for n in ('dev1','blind1')]
        u,v = (1-a/c)*100, (1-b/c)*100
        margins.extend([u,v])
        report += f"|{['Pooled','Worst regime'][i]}|{k.title()}|{c}|{a:.8f}|{u:.2f}%|{b:.8f}|{v:.2f}%|\n"
print('Binding margins',min(margins),max(margins))
assert min(margins)>=15 and max(margins)<=24
assert min(margins[:10])>=18
report += """
All five held-out pooled margins and four of the five worst-regime margins lie within 18–24%. The narrowest held-out margin is R8 timing at 16.41%, inside the 15–24% requirement. Limits were frozen before this seed ran. These observations describe the measured suites and do not guarantee bounds for every future random seed.
"""

report += """
|Exact requirement per run|Development|Held out|
|---|---:|---:|
|Clinical linkage including extra admission|91/91|91/91|
|Valid traces, landmarks and cycles including extra admission|2184/2184|2184/2184|
|Scored representative overlays|360/360|360/360|
|Fresh process replay|24/24|24/24|
|Continuous checks|55/55|55/55|
|Total checks|74/74|74/74|
|Rewards|1, 1|1, 1|

Exact requirements allow zero violations. The cgroup peak covers the entire offline container. The verifier independently samples worker high-water RSS. The table uses shell wall time including verifier startup.

|Run|Seconds|600 s / wall|Peak MiB|Worker MiB|
|---|---:|---:|---:|---:|
"""
for run in runs:
    sec, peak = timing(run)
    rss = read(run)['metrics']['peak_rss_mib']
    report += f'|{run}|{sec:.3f}|{600/sec:.2f}×|{peak:.1f}|{rss:.1f}|\n'

report += """
## Mechanical discrimination

The untouched starter and standalone bypass fail at the invoked linkage entry point. The bypass passes its separate interface smoke. The static implementation resolves the full ledger and uses quadratic fixed multi-lag ridge cancellation. The strong implementation uses 60 time-varying motion regressors, joint iterative harmonic and motion fitting, complex demodulation and systolic landmark detection. It uses the same seven harmonic orders and relative phase protection as the reference. Its broad lag bank lacks the reference's discrete joint delay estimation.

Pooled losses are in Trace, Slope, Timing, Contour, Overlay order. Counts reflect early termination on an unimplemented entry point.

|Control|Passed|Pooled losses|Pooled failures|Regimes failing ≥2|Reward|
|---|---:|---|---|---:|---:|
"""
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for name in controls:
    r = read(name)
    assert r['reward'] == 0
    m = r['metrics']
    count = r['counts']
    bad = {reg:failures(row,limits[1]) for reg,row in m['regimes'].items()}
    n = sum(len(v)>=2 for v in bad.values())
    if bad:
        assert len(bad) == 10
        assert all(c['status']=='pass' for c in r['cases'] if not c['name'].endswith('_sla'))
    else:
        assert 'NotImplementedError' in str(r['cases'])
    report += f"|{name}|{count['pass']}/{count['total']}|{show(m['pooled'])}|{', '.join(failures(m['pooled'], limits[0])) or 'Linkage blocked'}|{n if bad else '—'}|0.0|\n"
assert n>=4 and len(failures(m['pooled'],limits[0]))>=2
report += """
|Regime|Strong baseline violations|
|---|---|
"""
for k,v in bad.items():
    report += f"|{k}|{', '.join(v) or 'None'}|\n"

report += """
## Native Harbor 0.28.0

|Agent|Reward|Checks passed|Verifier seconds|Exceptions|
|---|---:|---:|---:|---:|
"""
for agent, reward in [('oracle',1.0), ('nop',0.0)]:
    job = sorted((ev/'harbor').glob('sql-213-'+agent+'-*'))[-1]
    stats = json.loads((job/'result.json').read_text())['stats']
    assert stats['n_completed_trials']==1 and stats['n_errored_trials']==0
    assert str(reward) in stats['evals'][agent+'__adhoc']['reward_stats']['reward']
    result = json.loads(next(job.glob('*/verifier/results.json')).read_text())
    assert result['reward']==reward
    if agent=='oracle':
        assert result['metrics']['regimes']==read('dev1')['metrics']['regimes']
        assert result['elapsed_sec']<=120
    report += f"|{agent}|{reward}|{result['counts']['pass']}/{result['counts']['total']}|{result['elapsed_sec']:.3f}|0|\n"

report += """
A separate regression used B’s original verify.py with the same unchanged population generator. It returned 1.0 on all 74 checks, with exactly the same regime means as the revised grader. The edge-check.log probe confirmed that an invalid landmark in the extra admission fails before any scored admission.

Reproduce the final gate with ./final-runs in this directory. The runs use two CPUs and the authorized ARM64 image. The public audit checks file hashes, executable bits, syntax, anonymity, consistency of the published limits and retention of the license outside the build context. Only CONTRACT.md changed on the public surface. The single smoke remains an interface check. Evidence comes from synthetic admissions and Docker runs. No clinical or frontier-model evaluation is claimed.
"""
assert read('unchanged')['counts']['pass'] == 74 and read('unchanged')['reward'] == 1
assert read('unchanged')['metrics']['regimes'] == read('dev1')['metrics']['regimes']
(root/'A-REPORT.md').write_text(report)
status = dict(status='ready_for_b', **{k:spec[k] for k in ('task_id','subdomain','stack','repo_url')},
              gpu_required=False, commit_sha=spec['head_sha'], real_system_mechanisms=[
                  'Clinical event revision linkage and temporal severity stratification',
                  'Joint nonlinear contact delay estimation and optical pulse recovery',
                  'Systolic landmarks, median cycles, correlation medoids and central pulse overlays'],
              wrong_controls_failed=len(controls), strong_baseline_failed_regimes=n)
(root/'A-STATUS.json').write_text(json.dumps(status, indent=2)+'\n')
