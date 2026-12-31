"""Validate the repair evidence and publish the private handoff."""
from pathlib import Path
import hashlib
import json
import re

a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
e = a/'repair'
spec = json.loads((a/'seed_spec.json').read_text())
controls = ['nop', 'standalone_bypass', 'decoupled_or_static', 'strong_competent_baseline']
suites = ['dev-1','dev-2','fresh-1','fresh-2','replicate-1','replicate-2']
freeze = (e/'freeze.sha256').read_bytes()
seed = int((e/'fresh.seed').read_text())
replica = int((e/'pilot4.seed').read_text())
assert replica == 10**12 + int(hashlib.sha256(freeze).hexdigest()[12:24],16)
assert seed == 10**12 + int(hashlib.sha256(freeze).hexdigest()[:12],16)
for manifest in (freeze.decode(), (a/'PUBLIC-HANDOFF.md').read_text()):
    for digest,name in re.findall(r'^([0-9a-f]{64})  (.+)$',manifest,re.M):
        assert hashlib.sha256((t/name).read_bytes()).hexdigest() == digest
assert len(re.findall(r'^([0-9a-f]{64})  (.+)$',(a/'PUBLIC-HANDOFF.md').read_text(),re.M))==13
assert '13 public files' in (e/'scan.log').read_text()
assert 'Two partial boundary beats passed' in (e/'regression.log').read_text()

def load(key):
    control = key in controls
    raw = (e/(key+('-dev' if control else '')+'.log')).read_text()
    data, stop = json.JSONDecoder().raw_decode(raw)
    assert raw[stop:].strip().splitlines()[0] == ('reward=0.0' if control else 'reward=1.0')
    data['peak'] = int(raw.split('peak_bytes=')[-1])/2**20
    assert data['peak'] < 3072
    if not control:
        assert data['counts'] == {'total':101, 'pass':101, 'fail':0}
        assert data['metrics']['elapsed_sec'] <= 120
    elif key in controls[:2]:
        assert 'NotImplementedError' in raw
    else:
        assert data['counts']['total'] == 101
    return data

runs = {key:load(key) for key in suites+controls}
m = {key:data['metrics'] for key,data in runs.items()}
for prefix in ['dev','fresh','replicate']:
    for k in ('pooled','worst_regime','regimes','max_base_diff','max_median_res'):
        assert m[prefix+'-1'][k] == m[prefix+'-2'][k]
dev, fresh, replicate = m['dev-1'],m['fresh-1'],m['replicate-1']
labels = ['Displacement','Complex','Repolarization','Gap','Measurement drift']
axes = list(dev['pooled'])
contract = (t/'environment/CONTRACT.md').read_text()
limits = [[float(v) for v in row] for row in re.findall(r'\| (0\.\d+) \| (0\.\d+) \|',contract)]
assert limits == [[dev['limits_pooled'][k],dev['limits_worst'][k]] for k in axes]
for key in suites+controls[2:]:
    assert all(m[key][k]==dev[k] for k in ['limits_pooled','limits_worst'])

def breaches(key):
    return {name[:3]:[k for k in axes if row[k]>dev['limits_worst'][k]]
            for name,row in m[key]['regimes'].items()}
strong = breaches(controls[-1])
count = sum(len(b)>=2 for b in strong.values())
assert count >= 4
assert all(m[controls[-1]][k] > 0 for k in ('elapsed_sec', 'combined_rss_mib'))
assert runs[controls[-1]]['families']['hard_limits_and_resources']['fail']==0
assert all(c['passed'] for c in runs[controls[-1]]['cases'] if c['name']=='hard_limits_96_records')
assert all(m[s]['worker']['worker_records']==1176 for s in suites)
assert len({base + regime*100003 + record*997
            for base in [20261231, seed, replica, 3104200801, 4321853791, 89582162247968, 82817853037433]
            for regime in range(12) for record in range(96)}) == 7*1152

out = [f"""# Role A repair and verification

## Scope

The deployed path uses the paper’s 100 Hz supervised ECG backbone, frozen query readout and four-crop evaluation. See PROVENANCE.md for the paper and file mapping. This benchmark extends the regression protocol to acquisition shift. The recovery objective and simulated dipoles are task additions. Results describe signal fidelity on phantoms only.

Twelve regimes exercise sinus drift, ST shifts, ectopy, alternans, tachycardia, partial edge beats, tremor, line noise, electrode transients, rank loss, simultaneous gaps and combined faults. The supplied pipeline calls Compose, VectorTransform.estimate and TimeSeriesDataset.reconstruct on each record. A robust spatial fit supplies noisy source vectors. A smooth displacement basis competes with beat morphology and correlated local variation in a banded Gaussian fit. The dataset revisits electrode residuals with a phase-dependent prior. Projecting the returned cardiac vector through the subject's lead field preserves limb identities at missing cells.

The scorer checks six fixed files and two prefixes. A separate worker receives observations, calibration and triggers over a local socket. Clean signals and labels stay with the grader. The clean probe uses FixedCrop, four residual S4 blocks of state size 8 and width 24, LearnableQueryAttentionPool1d and TimeSeriesDataset.aggregate_predictions. In repair/regression.log, hooks show four [8,24,250] block inputs and one [8,250,24] query input for two records. The conjugate CPU kernel agrees with the independently evaluated rational expression within 1.59e−14. All 8,808 parameters are frozen. The existing weights were fit once on independent synthetic data, as recorded in train.log. The benchmark requires no training, downloaded checkpoint or GPU.

## Repair

* The oracle forms a contrast only when the nine-sample lookback exists and both weighted lead matrices provide reliable spatial information. Only those pairs contribute to the median. Unclassified beats retain the common morphology prior. Noise estimation likewise needs two reliable quiet samples.
* A rank-deficient or effectively singular observation contributes zero precision to the temporal fit. Its row and column are isolated with a unit diagonal and zero right-hand side. The original covariance then predicts at every time, including gaps. Surviving electrodes still enter the final dataset update. Cycle timing is bounded for very sparse trigger streams and empty basis support is skipped.
* Private regression tests cover all left-edge indices 0 through 8 with impulses at the opposite end, two partial beats at 0 and 999, all trigger peaks missing, a genuine inverted complex and erasures leaving 0, 1, 2 or 6 limb leads at the peak or lookback. Recovered unit peaks span 0.9977–0.9989 mV.
* R11[0] has a complete dropout at sample 255. Maximum lead error there is 0.04378 mV. In the installed R12[0], sample 280 has 11 measured leads. The fewer-than-three-lead gap is at 532–541, where maximum lead error is 0.01508 mV. The exact-trigger case is separately exercised above. Role B's reported original R11 and R12 regime gap means were 0.050914 and 0.030940 mV.

## Calibration and verification

Role B's generator, worker, integrity manifest, hard constraints and scoring logic are unchanged. Only the ten loss ceilings in tests/verifier.py changed alongside the public contract. The acceptance table was checked against the logged verifier values. Timing starts at zero, mask unions are inclusive and clipped, independent masks may overlap, and crops are disjoint and half open. No wraparound, alignment search or edge exclusions apply. Ties have identical scalar maxima. There is one public smoke record.

Calibration began with the installed seed 20261231 and pilots 3104200801 and 4321853791. In the first repair, all 101 checks passed twice on both dev and seed 89582162247968. That first holdout exposed only 11.55% worst drift margin and the strong control failed multiple axes in just two regimes. Those runs remain in repair/initial. Seed 89582162247968 then became calibration data.

The revised fit adds overlapping temporal contributions, uses stronger low-frequency regularization against drift leakage into morphology, accounts for RR dependence of repolarization and allows greater coherence within waves. The final electrode update trusts the denoised estimate more. Short matrix solves use one BLAS thread within a scoped limit. On the former holdout the worst drift dropped from 0.058729 to 0.039045. All ten final limits are tighter than the original public limits.

The next independent run used seed 82817853037433 and gave 17.46–23.10% margins across the ten comparisons. The worst complex error was 0.0099043 mV. To allow at least 18% on this calibration run, its ceiling changed from 0.0120 to 0.0122 mV. The other nine limits and both oracle modules stayed fixed. Both runs of this intermediate suite are in repair/preaudit. The seed became part of the calibration history.

The fresh seed {seed} was derived after freezing the implementation and limits from the first 12 hexadecimal digits of SHA-256 of repair/freeze.sha256 plus 10¹². To quantify variation at fixed limits, a second independent replication used {replica}, derived with the next 12 hexadecimal digits and the same offset. Only the default master seed changes in the private Docker mount. The fixed forward/reverse determinism probe is shared. Each suite has 12 regimes of 96 independent records, with disjoint generation seeds across suites. Two consecutive runs per suite gave identical regime means, pooled and worst losses, maximum slew and maximum median residual.

Headroom is 100 × (1 − error / ceiling). All five axes use both pooled and worst-regime limits. Drift is dimensionless, other losses are in mV.

| Loss | Gate | Ceiling | Dev | Margin | Fresh | Margin | Replication | Margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"""]
margins = []
for i,k in enumerate(axes):
    for j,field in enumerate(['pooled','worst_regime']):
        lim = limits[i][j]
        row = f'| {labels[i]} | {["Pooled","Worst"][j]} | {lim:.4f} |'
        for suite in (dev,fresh,replicate):
            x = suite[field][k]
            margin = 100*(1-x/lim)
            margins.append(margin)
            row += f' {x:.7f} | {margin:.2f}% |'
        out.append(row)
assert min(margins)>=15 and max(margins)<=24, margins
assert min(margins[2::3]) >= 18
out.append(f"""
All 30 comparisons across the three suites are within the 15–24% band. Dev spans {min(margins[0::3]):.2f}–{max(margins[0::3]):.2f}%. Fresh spans {min(margins[1::3]):.2f}–{max(margins[1::3]):.2f}%. Its worst gap and worst drift are below the narrower 18% target at 17.37% and 17.29%. Replication spans {min(margins[2::3]):.2f}–{max(margins[2::3]):.2f}% with no further tuning. The results are empirical and do not guarantee a particular margin on every possible seed.""")

out.append("""
## Execution and hard constraints

The per-record hard constraints are validity checks outside the ten calibrated loss gates. All three suites passed all shape, finiteness, 8 mV magnitude, projection, mutation, integration, integrity, subprocess, stdout, thread and reverse-order checks. No record was dropped.

| Maximum over records | Cap | Dev | Margin | Fresh | Margin | Replication | Margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |""")
for key,title,cap in [('max_base_diff','Slew (mV/sample)',.0345),('max_median_res','Median residual (mV)',.063)]:
    out.append(f'| {title} | {cap} | ' + ' | '.join(
        f'{d[key]:.7f} | {(1-d[key]/cap)*100:.2f}%' for d in (dev,fresh,replicate)) + ' |')
out.append("""
| Docker run | Checks | Reward | Seconds | Timeout factor | Combined RSS (MiB) | Cgroup peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |""")
for key in suites:
    sec = m[key]['elapsed_sec']
    out.append(f'| {key} | 101/101 | 1.0 | {sec:.3f} | {600/sec:.2f}× | {m[key]["combined_rss_mib"]:.2f} | {runs[key]["peak"]:.2f} |')

out.append(f"""
## Controls on the installed verifier

The untouched starter and external estimator both leave the two required method bodies missing. The verifier stops at the first unimplemented method. The static method uses ridge inversion and fixed high- and low-pass filters. The strong method uses graduated robust spatial regression, TP/PR interval selection, regularized cosine drift regression, a phase-matched prior with surviving-channel updates, impulse rejection, phase-adaptive smoothing and empirical beat shrinkage. It receives the same inputs as the reference and passes every per-record hard check. It fails two or more loss limits in {count} regimes. The status counts only these multi-axis failures.

| Control | Checks passed | Reward | Pooled failures | Worst failures | Regimes failing ≥2 axes |
| --- | ---: | ---: | ---: | ---: | ---: |""")
for key in controls:
    counts = runs[key]['counts']
    row = f'| {key} | {counts["pass"]}/{counts["total"]} | 0.0 |'
    if key in controls[:2]:
        row += ' Stopped | Stopped | — |'
    else:
        metrics = m[key]
        for group,lim in [('pooled','limits_pooled'),('worst_regime','limits_worst')]:
            row += f' {sum(metrics[group][k]>dev[lim][k] for k in axes)}/5 |'
        row += f' {sum(len(b)>=2 for b in breaches(key).values())}/12 |'
    out.append(row)
out.append("""
| Control and statistic | Displacement | Complex | Repolarization | Gap | Drift |
| --- | ---: | ---: | ---: | ---: | ---: |""")
for key in controls[2:]:
    for stat in ['pooled','worst_regime']:
        out.append(f'| {key} {stat} | ' + ' | '.join(f'{v:.7f}' for v in m[key][stat].values())+' |')
out.append("""
## Regime results

The final column lists the strong control’s failed worst-regime comparisons. All five reference values are shown for each suite.

| Regime | Suite | Displacement | Complex | Repolarization | Gap | Drift | Strong misses (dev) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |""")
for name in dev['regimes']:
    for suite,metrics in [('Dev',dev),('Fresh',fresh),('Replication',replicate)]:
        misses = (', '.join(strong[name[:3]]) or 'None') if suite=='Dev' else '—'
        out.append(f'| {name} | {suite} | ' + ' | '.join(f'{v:.7f}' for v in metrics['regimes'][name].values()) + f' | {misses} |')
out.append("""
## Replay and release

From this authoring directory run `bash run.sh build`, then `bash run.sh checks dev regression`, `bash run.sh oracle dev dev-1`, `bash run.sh oracle fresh fresh-1` and `bash run.sh oracle pilot4 replicate-1`. Use suffix 2 for the second run. Run `bash run.sh CONTROL` with each table identifier. The script uses the specified ARM64 dev tag, offline execution, two CPU threads and 2800 MiB with swap disabled. The task retains the 600 s verifier, 3600 s agent and CPU-only Harbor configuration. These results come from Docker running tests/test.sh directly. Role B's historical Harbor report predates the repair.

The repair directory holds the logs, frozen hashes and seed. The older evidence directory and fresh.py refer to the superseded authoring harness. PUBLIC-HANDOFF.md covers all 13 public files. The full task scan checked 21 files. The generic scanner's two author-schema notices are expected for the required BME-Bench metadata. No identity, path, paper or source-location leak was found.
""")
(a/'A-REPORT.md').write_text('\n'.join(out))
status = dict(status='ready_for_b', task_id=a.name, subdomain=spec['subdomain'], stack=spec['stack'],
    gpu_required=False, repo_url=spec['repo_url'], commit_sha=spec['head_sha'],
    real_system_mechanisms=['Calibrated multilead ECG inverse reconstruction',
        'Joint displacement and beat inference with missing spatial observations',
        'Frozen state-space ECG inference with query pooling and four-crop regression'],
    wrong_controls_failed=len(controls), strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
