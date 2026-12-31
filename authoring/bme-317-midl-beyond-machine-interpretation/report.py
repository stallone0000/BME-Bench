"""Rebuild the private repair report from Docker and Harbor evidence."""
import ast
import json
import re
from pathlib import Path
from datetime import datetime

a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
e = a/'repair'
seed = (e/'fresh.seed').read_text().strip()
spec = json.loads((a/'seed_spec.json').read_text())
limits = [ast.literal_eval(n.value) for n in ast.parse((t/'tests/b_grade.py').read_text()).body
          if isinstance(n,ast.Assign) and n.targets[0].id.endswith('_LIMITS')]
names = ['QRS','Surrounding','Slope','Correction','Confirmation']
keys = list(limits[0])
def results(name):
    return json.loads((e/name/'results.json').read_text())

def worst(r, k):
    return (max if limits[1][k][0]=='<=' else min)(r['sites'], key=lambda s:s['scores'][k])
def margin(x, lim):
    return (x/lim[1]-1)*(100 if lim[0]=='>=' else -100)

lines = [f"""# ECG restoration and paired report transfer · Role A repair

## Scope and changes

The CPU path uses the prefetched, pinned implementation documented in PROVENANCE.md. The exact filter and normalization body (data lines 55–93) and paired loss (loss lines 47–67) were byte-compared with upstream by audit.py. For every recording the stream runs the original 0.5 Hz high-pass filter, 50 and 60 Hz notches and per-lead standardization at a 250 Hz sample rate. The restored beat stack is the only input to the descriptors. For each of two statement fields per site the fixed reader fits a deterministic regularized projection on 54 support reports. The two log-sum-exp terms and the penalty for machine-only statements enter the gradient. Only the 90 query rows enter accuracy scores. The site projection uses a canonical phrase basis in place of the large text encoder. The data are synthetic and support no clinical conclusions.

The old signed two-sample scale could collapse on reversed precordial polarity. The repaired encoder uses the absolute precordial QRS envelope, retains signed and absolute forces and clips both matrices at ±10. The frontal features use a localized principal force with smooth angular boundary features. All six precordial acquisition gains and at least four of six limb gains are unity. The other limb gains are fixed within a recording in [0.5, 2]. The contract now defines this physical reference, the inclusive end marks, smaller interface batches, repeat tolerance and the original starter prefix boundaries.

The oracle estimates sparse inverse gains from a robust template before beat fitting. It compares the residual energy outside the limb subspace with zero, one or two free gains, regularizing weak channels. Joint regression estimates beat amplitude, rotation, duration and shifts about spatially denoised templates. Radial limiting and reconstruction of the dependent leads preserve the four identities through final ±5 mV clipping. On site 03 the reported QRS and slope errors fell from 0.09152 and 0.10903 to {results('dev-1')['sites'][3]['scores']['qrs_error']:.5f} and {results('dev-1')['sites'][3]['scores']['slope_error']:.5f}.

## Evidence and reproduction

The first repaired development pass scored 37/37 under the previous limits (repair/calibration). That improvement left excessive margin on the physical axes. All ten limits were tightened in the contract and verifier together. Only thresholds changed in the grader. The independent generator, scoring formulas, case checks, public code and upstream integration are unchanged. The old Role A phantom with arbitrary channel gains is retired. This report supersedes the initial evidence/ and calibration/ directories.

Build environment/ as `bmebench-a-{a.name}:dev`. Run `./verify dev`, `./verify {seed}`, `./verify controls` and `./probes` here. The repair/ directory holds the build log, frozen file digests, seed and results. Both suites run the same independent Role B phantom with twelve distinct site configurations across six stress families. Each pair varies line frequency, severity and report bias. The fresh seed {seed} was drawn after freezing the thresholds and oracle. It namespaces each site's seed and the boundary seed in a disposable copy, regenerating all waveforms and reports. This measures new draws within the same simulator.

Each manual run used an isolated, network-disabled ARM64 container with two CPUs, two-thread settings, a 3 GiB cgroup limit and no GPU. Wall times include the full test.sh. Peak memory is the cgroup high-water mark. Each suite reproduced every site and pooled score exactly in both runs.

| Run | Checks | Reward | Seconds | Peak MiB | Timeout multiple |
|---|---:|---:|---:|---:|---:|"""]
data=[]
for suite in ['dev',seed]:
    pair=[]
    for n in [1,2]:
        name=f'{suite}-{n}'
        r=results(name)
        log=(e/name/'run.log').read_text()
        m=re.search(r'real\s+(\d+)m([.\d]+)s',log)
        tm=int(m[1])*60+float(m[2])
        peak=int(log.splitlines()[-1])/2**20
        assert r['reward']==1 and r['counts']['pass']==37 and tm<120 and peak<=3072
        lines.append(f'| {name} | 37/37 | 1.0 | {tm:.3f} | {peak:.2f} | {600/tm:.2f}× |')
        pair.append(r)
    for key in ['pooled','sites','families']:
        assert pair[0][key]==pair[1][key]
    assert [x['name'] for x,y in zip(pair[0]['cases'],pair[1]['cases']) if x!=y] in ([],['memory_budget_3gib'])
    data.append(pair[0])
lines += ['','Native Harbor 0.28.0 ran both agents in the main container with a forced build. Job records are in repair/harbor/.','','| Agent | Reward | Exceptions | Verify seconds |','|---|---:|---:|---:|']
for mode in ['oracle','nop']:
    job=e/'harbor'/f'sql-317-{mode}'
    trial=json.loads(next(job.glob('*/result.json')).read_text())
    assert trial['exception_info'] is None and trial['reward_valid']
    reward=trial['verifier_result']['rewards']['reward']
    assert reward==float(mode=='oracle')
    if mode=='oracle':
        assert json.loads(next(job.glob('*/verifier/results.json')).read_text())['sites']==data[0]['sites']
    event=trial['verifier']
    tm=(datetime.fromisoformat(event['finished_at'])-datetime.fromisoformat(event['started_at'])).total_seconds()
    lines.append(f'| {mode} | {reward:.1f} | 0 | {tm:.3f} |')
lines += ['','## Continuous limits','',
'Margin is the signed passing distance divided by the applicable threshold. The site lock uses the limiting site per axis, shown in parentheses. Easier individual sites may have more headroom. Decisions use unrounded scores.','',
'| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |','|---|---|---:|---:|---:|---:|---:|']
for i,group in enumerate(limits):
    for label,k in zip(names,keys):
        lim=group[k]
        row=['Pooled' if not i else 'Worst site',label,f'{lim[0]} {lim[1]:.3f}']
        for r in data:
            rec=worst(r,k)
            x=rec['scores'][k] if i else r['pooled'][k]
            pct=margin(x,lim)
            assert 18 <= pct <= 24, (k,pct)
            row.extend([f'{x:.7f}'+(f" ({rec['site_id']:02d})" if i else ''),f'{pct:.2f}%'])
        lines.append('| '+' | '.join(row)+' |')
lines += ['','## Hard checks','',
'All four oracle passes covered 17,280 scored-site beats including support plus the separate boundary probe. Each passed 4/4 integrity checks, both hook interfaces, all finite and shape checks, process exit, site isolation, the memory gate, all 60 site comparisons and all five pooled comparisons. The sole smoke batch returned shapes (2,9,12,156), (2,6) and (2,40).','',
'| Suite | Peak mV ≤ 5 | Peak descriptor ≤ 10 | Limb error ≤ 1e−5 mV | Repeat difference ≤ 1e−6 |','|---|---:|---:|---:|---:|']
for suite,r in zip(['Dev','Fresh'],data):
    checks=[c['detail'] for c in r['cases'] if c['family']=='physical_invariants_and_boundaries']
    peaks=[max(d[k] for d in checks) for k in ['max_abs_beat','max_abs_feat','max_limb_identity_err']]
    repeat=next(c['detail'] for c in r['cases'] if c['name']=='determinism_and_site_isolation')
    lines.append(f'| {suite} | {peaks[0]:.6f} | {peaks[1]:.6f} | {peaks[2]:.3g} | {max(repeat.values()):.3g} |')
lines+=['','Additional private regression probes cover the former polarity failure, every single and paired endpoint gain assignment on a full-rank clean trace, and saturation under extreme input. The following diagnostics are separate from scoring.','','```',(e/'probes.log').read_text().strip(),'```']
controls = ['nop','standalone_bypass','decoupled_or_static','classical','calibrated_classical','strong_competent_baseline']
lines+=['','## Control discrimination on development sites','',
'The standalone program supplies a separate NPZ restoration path, leaving both required hooks unimplemented. It and the starter stop at the first batch. The static control runs fixed band limiting, limb projection and the repaired encoder. The classical control is the unchanged Role B interpolation, Hampel, notch, 45 Hz low-pass, beat-edge detrend, active-lead least squares and clinical feature pipeline. The calibrated classical control adds the oracle calibration, radial bounds and encoder. The strong spectral control also gets the oracle gain and feature stages. It uses diastolic detrending, robust beat centering and data-adaptive eigenvalue shrinkage of beat residuals. All four numerical controls pass the invariant checks.','',
'| Control | Checks passed | Reward | Failed pooled axes | Failed site IDs | Families missed / 6 |','|---|---:|---:|---|---|---:|']
table=['','Each entry below gives the pooled score followed by the number of failed site limits for that axis.','',
'| Control | QRS | Surrounding | Slope | Correction | Confirmation |','|---|---:|---:|---:|---:|---:|']
miss={}
for mode in controls:
    r=results(mode)
    assert r['reward']==0
    counts=r['counts']
    failed=[s for s in r['sites'] if not s['passed']]
    families=len(set(s['regime'] for s in failed))
    miss[mode]=(len(failed),families)
    if not r['sites']:
        assert mode in controls[:2] and 'EOF' in r['fatal_error']
        desc='No hook output | — | —'
    else:
        assert len(r['sites'])==12 and not r['fatal_error']
        assert not r['families']['physical_invariants_and_boundaries']['fail']
        bad=[label for k,label in zip(keys,names) if margin(r['pooled'][k],limits[0][k])<0]
        desc=', '.join(bad)+' | '+', '.join(f"{s['site_id']:02d}" for s in failed)+f' | {families}'
        misses=[sum(margin(s['scores'][k],limits[1][k])<0 for s in r['sites']) for k in keys]
        table.append('| '+mode+' | '+' | '.join(f"{r['pooled'][k]:.7f} / {count}" for k,count in zip(keys,misses))+' |')
        if mode=='calibrated_classical':
            assert len(bad)>=2 and families>=4
        if mode in controls[-2:]:
            assert sum(v>=4 for v in misses)>=2 and len(failed)>=4
    lines.append(f"| {mode} | {counts['pass']}/{counts['total']} | 0.0 | {desc} |")
lines.extend(table)
lines+=['','The calibrated classical baseline fails two pooled axes and nine site configurations in five stress families. The spectral baseline passes the pooled surrounding-wave limit but misses four site limits on that axis and four on slope. Those failures span five distinct site configurations in three families. Both pass the credit limits. The remaining gap comes from resolving the waveform under interference, even with a strong report representation.','',
'## Handoff','',
'The public digest inventory and anonymity check are in PUBLIC-HANDOFF.md. The paper, pinned repository, verification logs and controls remain outside the task. No models, clinical records or external services are required at evaluation time. The earlier Role B report and status describe the pre-repair task and are retained for the independent reviewer.']
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],
            real_system_mechanisms=['250 Hz 12-lead ECG filtering and beat-specific restoration','Sparse limb gain calibration with Einthoven and Goldberger constraints','Paired expert-positive and machine-only negative report transfer'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=miss['strong_competent_baseline'][0],
            strong_baseline_failed_families=miss['strong_competent_baseline'][1],
            calibrated_classical_failed_sites=miss['calibrated_classical'][0],calibrated_classical_failed_families=miss['calibrated_classical'][1],
            harbor_oracle_reward=1.0,harbor_nop_reward=0.0,dev_rewards=[1.,1.],fresh_seed=int(seed),fresh_rewards=[1.,1.])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
