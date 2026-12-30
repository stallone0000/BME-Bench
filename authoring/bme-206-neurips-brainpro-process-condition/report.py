"""Assemble the private handoff only after checking complete Docker logs."""
from pathlib import Path
import json, re, hashlib, subprocess
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
f=(a/'holdout.seed').read_text().strip()
subprocess.run(['sha256sum','--check',str(a/'frozen.sha256')],cwd=t,check=True)
subprocess.run(['python3','public.py'],cwd=a,check=True)
spec=json.loads((a/'seed_spec.json').read_text())
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=a/'upstream-repo',text=True).strip()==spec['head_sha']
winner=(a/'a-controls/r0_winner/spatial.py').read_bytes()
assert hashlib.sha256(winner).hexdigest()=='1a2c8392462b4307721485245bb53b46bb54c0913e318e9c18a3ec59cf1bf9e2'
assert '12/12 passed' in (a/'gates/audit.log').read_text()
assert f not in ('31409037','161242088463250','30821058')
def load(mode,seed='dev',run=1):
    path=a/'gates'/f'{mode}-{seed}-{run}.log'
    s=path.read_text()
    r=json.loads(s[s.index('{'):])
    assert r['counts']['total']==35
    r['wall']=int(re.search(r'wall_seconds (\d+)',s)[1])
    r['reward']=float(re.search(r'^reward ([.\d]+)',s,re.M)[1])
    assert r['reward']==(mode=='oracle')
    r['checks']={row['name']:row for row in r['cases']}
    r['reg']={row['name']:row['details']['scores'] for row in r['cases'] if 'scores' in row['details']}
    u=r['summary']
    assert u['seed']==(31409037 if seed=='dev' else int(seed))
    assert u['sessions_per_regime']==28
    if mode in ('nop','standalone_bypass'):
        assert not r['reg'] and 'NotImplementedError' in str(r['cases'])
    else:
        assert len(r['reg'])==12
        assert all(row['passed'] for row in r['cases'] if row['family'] in ('integrity_and_antibypass','stream','calibration_adjoint_exactness','boundary_determinism_and_resources'))
        assert sum(u['sessions_completed'])>=12
    return r
dev,dev2,valid,valid2=[load('oracle',s,i) for s in ('dev',f) for i in (1,2)]
oracle=[dev,dev2,valid,valid2]
for x,y in ((dev,dev2),(valid,valid2)):
    assert x['reg']==y['reg']
    for k in ['pooled','worst_regime']:
        assert x['summary'][k]==y['summary'][k]
names=list(dev['summary']['pooled'])
def caps(key):
    return {n:dev['checks'][key+'_'+n.lower()]['details']['ceiling'] for n in names}
p,w=caps('pooled'),caps('worst_regime')
def miss(r):
    return {reg:[n for n in names if v[n]>w[n]] for reg,v in r['reg'].items()}
def nfail(r,minimum=1):
    return sum(len(m)>=minimum for m in miss(r).values())
def scores(d):
    return ', '.join(f'{d[k]:.6f}' for k in names)
modes=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
ctrl={m:load(m) for m in modes}
strong=ctrl[modes[1]]
unseen=load(modes[1],f)
assert nfail(strong,2)>=4
assert nfail(ctrl['r0_winner'],6)==12
margins=[]
for r in oracle:
    assert r['counts']['pass']==35 and r['summary']['sessions_completed']==[28]*12
    for k,lim in [('pooled',p),('worst_regime',w)]:
        for n in names:
            margins.append(100*(1-r['summary'][k][n]/lim[n]))
worst=max(r['wall'] for r in oracle)
print('Margins',min(margins),max(margins),'worst wall',worst)
assert min(margins)>=15 and max(margins)<=24 and (worst+1)*4<=580
lines=[]
def put(s=''):
    lines.append(s)
put('''# Round 1 engineering report

## Decision

Ready for independent Role B verification. The archived Round 0 trial earned 1.0. The identical submission now earns 0.0 on numerical performance in all 12 regimes. Both the development and fresh-seed oracle runs passed twice. The five negative controls all earned 0.0. These Docker results measure the implemented controls. A new blind solver success rate remains unknown.

## System and grounding

CPU-only T01_BSP, neuro-signal, ARM64. See PROVENANCE.md for the pinned paper sections and source lines. Upstream commit 776d73efa7718c2bd6675581dbcbb7f04870596d was checked locally. The original license remains byte-identical and restricts redistribution and use to non-commercial purposes.

* The release's 60-lead template, parity groups and align_eeg define acquisition order and group labels. The cue selects one of three protocol banks paired with the shared bank. Frozen coarse regional means and fine electrode filters define synthesis. Hooks before both PyTorch activations independently measure the basis response across six geometries and two live calibrations.
* MaskedWindow executes patchification, zero-token masking and inverse patchification on the device readings. The upstream regional loss scores reconstructed voltage. The actual SpatialLearner evaluates GELU and GroupNorm on both branch voltages and their sum. All retained leads enter scoring even during erasure.
* The streaming sensor model is a synthetic engineering extension. A 10-second session has 100 sequential 20-sample callbacks. No callback receives a view of later data or dynamics. The runner copies each return immediately. Fractional delay, group resynchronization, reference pickup, continuously evolving electrode offsets and intermittent contact faults interact across packet losses. A public two-frame smoke test checks the interface only.
* architecture.md gives the design history and numerical method. The oracle uses the pilot response and the full joint boundary distribution of the neural, reference and electrode states. No access to fixture files, seeds or labels is required. The public description defines the forward model and scoring without prescribing the inverse. This task does not train a model or claim clinical validation.

## Release evidence

An earlier validation seed (161242088463250) passed twice but had 25.81% and 24.11% worst-regime headroom on Shared and Selected. It became calibration data. Their regime ceilings changed from 1.58 and 1.48 to 1.535 and 1.46. The oracle, data generator, scoring definitions and other ten ceilings were held fixed. The first freeze and logs are kept in pilots/r1/first-freeze.

The release scripts ran in isolated containers from bmebench-a-bme-206-neurips-brainpro-process-condition:r1 with two cores, all four thread limits at two, 3 GiB memory and networking disabled. verify.sh installs the candidate and runs the same tests/test.sh on every control. A numeric suite argument changes only the master seed in a temporary verifier copy. frozen.sha256 covers all task files. public.py verifies the public handoff, license, resource configuration, exclusion list and all twelve ceilings. The earlier B and C reports cover Round 0. This is Role A evidence only.
''')
put(f'Development seed 31409037 and fresh seed {f} each generated 12 × 28 independent sessions, 33,600 committed frames per complete run. The validation seed was drawn after the task hashes were frozen. Both repeats agreed exactly on all 72 regime scores and both aggregate vectors within each suite. The six axes are listed in metric-vector order below. Headroom is 100 × (1 − score/ceiling), checked before rounding.\n')
put('| Axis | Pool limit | Dev | Margin | Fresh | Margin | Worst limit | Dev max | Margin | Fresh max | Margin |')
put('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for n in names:
    row=[n]
    for k,lim in [('pooled',p),('worst_regime',w)]:
        row.append(str(lim[n]))
        for r in [dev,valid]:
            v=r['summary'][k][n]
            row.extend([f'{v:.6f}',f'{100*(1-v/lim[n]):.2f}%'])
    put('| '+' | '.join(row)+' |')
put()
put('| Oracle suite | Reward | Checks | Verifier s | Wall s | 580 s guard / wall | RSS MiB | Max amplitude µV | Max map error | Replay error |')
put('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for label,r in zip(['Dev 1','Dev 2','Fresh 1','Fresh 2'],oracle):
    u=r['summary']
    amp=r['checks']['all_returned_frames_contract_and_amplitude_cap']['details']
    err=max([amp['adjoint_max_err']]+[c['details']['max_abs_err'] for c in r['cases'] if c['family']=='calibration_adjoint_exactness'])
    diff=r['checks']['prefix_replay_with_received_zero']['details']['max_difference']
    put(f'| {label} | 1.0 | 35/35 | {u["total_verify_sec"]} | {r["wall"]} | {580/r["wall"]:.2f}× | {u["peak_rss_mib"]} | {amp["max_abs_uv"]:.3f} | {err:.2g} | {diff:.2g} |')
put(f'''
All measured continuous margins are {min(margins):.2f}%–{max(margins):.2f}%. The slowest reported whole-second wall measurement leaves {580/worst:.2f}× under the inner guard and {600/worst:.2f}× under the verifier allocation. Hard requirements are binary. Limits are 1000 µV, 1e−10 map error, 1e−9 µV replay error, and 3072 MiB peak RSS. The unchanged file checks, live parameter sensitivity, input immutability, dtype, shape and finiteness checks passed on all oracle runs.

## Discrimination

The previous winner was recovered from the final numbered source listing and both later edits, including its thread control. The preserved module has the original callbacks and frozen prefix. See a-controls/r0_winner/README.md for evidence hashes. Its whole-window gain, AR and packet likelihood calculations execute unchanged on each delivered frame. They lack inter-frame state and the delayed observation model. The strong baseline keeps the new robust transfer estimation and complete within-frame solver, with scalar electrode filters between frames. The static control uses the correct adjoint and noise-weighted ridge reconstruction with a reference. The standalone program runs a weighted pseudoinverse and temporal filter outside the model. It never supplies the required methods. The no-op leaves the image untouched.

Scores marked ≥ are lower bounds obtained by assuming zero error for all remaining sessions once all six regime budgets are already exceeded. Each such failure is irreversible by nonnegativity. The no-op and standalone controls stop at the missing implementation. Their skipped cases do not count as numerical misses.

| Control | Reward | Checks | Sessions | Pooled vector | Pooled misses | Regimes missed | Regimes missing ≥2 axes | Wall s |
|---|---:|---:|---:|---|---:|---:|---:|---:|''')
for label,r in list(ctrl.items())+[('Strong on fresh',unseen)]:
    u=r['summary']
    row=['—']*4
    if r['reg']:
        row=[('≥ ' if u['lower_bounds'] else '')+scores(u['pooled']),sum(u['pooled'][n]>p[n] for n in names),nfail(r),nfail(r,2)]
    put(f'| {label} | 0.0 | {r["counts"]["pass"]}/35 | {sum(u["sessions_completed"])} | '+ ' | '.join(map(str,row))+f' | {r["wall"]} |')
put()
put('| Development regime | Oracle vector | Strong vector | Strong misses | R0 missed axes |')
put('|---|---|---|---|---:|')
for reg,ds in dev['reg'].items():
    put(f'| {reg} | {scores(ds)} | {scores(strong["reg"][reg])} | {", ".join(miss(strong)[reg]) or "—"} | {len(miss(ctrl["r0_winner"])[reg])} |')
put('''
Full precision results, per-regime counts, timings and memory observations are in gates/*.log. The separate Docker audit in gates/audit.log checked all 12 regimes. It independently rebuilt the delayed observation matrix and posterior covariance, recomputed each loss, compared hook responses and masks, tested exact zero loss at truth and rejected malformed returns. Run public.py and report.py to recheck the recorded evidence. The verifier uses a shared Python process, with the public prohibition on caller inspection and runner changes. It does not provide an OS security boundary against a malicious root submission.''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain='T01_BSP',stack='neuro-signal',gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],
 real_system_mechanisms=['Live fine and grouped EEG spatial filters and packet masking','Frame-causal source separation with delayed measurements and resynchronization','Continuous electrode polarization and shared reference state','Slow branch voltages, weighted total, nonlinear features and packet continuity'],
 wrong_controls_failed=5,strong_baseline_failed_regimes=nfail(strong),strong_baseline_multiple_axis_failed_regimes=nfail(strong,2),r0_winner_reward=0.0,
 oracle_dev_rewards=[1.0,1.0],oracle_validation_rewards=[1.0,1.0],headroom_pct=[round(min(margins),3),round(max(margins),3)],minimum_runtime_factor=round(580/worst,2))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
