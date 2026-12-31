"""Read only frozen verifier evidence. Refuse to mark ready on a failed release gate."""
import json, os, sys, subprocess
from pathlib import Path
from check_setup import a, r, t, seed, val
os.chdir(r)
def read(name):
    d=json.loads(Path(name,'results.json').read_text())
    assert d['reward']==float(Path(name,'reward.txt').read_text())
    assert 'verifier_crash' not in d['families']
    return d
def scored(d):
    return {c['name']:c for c in d['cases'] if 'windows' in c}
def margin(c):
    return 100*(1-c['value']/c['limit'])
def margins(d):
    return [margin(c) for c in d['cases'] if 'value' in c]
def faults(d):
    return {k:[m for m in row if not scored(d)[k+'_'+m]['passed']] for k,row in val('LIMITS').items()}
def checkcases(d):
    assert len(scored(d))==30
    for c in d['cases']:
        if 'windows' in c:
            k,m=c['name'].rsplit('_',1)
            assert c['limit']==val('LIMITS')[k][m]
            assert c['passed']==(c['value']<=c['limit'])
        else:
            assert c['passed'], c
    for m in 'EQACPD':
        pool=scored(d)['pooled_'+m]
        parts=[scored(d)[k+'_'+m] for k in val('LIMITS') if k!='pooled']
        assert sum(c['windows'] for c in parts)==pool['windows']
        assert abs(sum(c['value']*c['windows'] for c in parts)/pool['windows']-pool['value'])<1e-12
    assert scored(d)['pooled_E']['windows']==82944
oracles=['oracle_dev','oracle_dev_repeat','oracle_fresh','oracle_fresh_repeat']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
names=oracles+controls
for name in names:
    if not Path(name,'results.json').exists(): continue
    d=read(name)
    print(name,d['reward'],d['counts'],d['elapsed_sec'],d['memory_mib']['combined'])
    if name in oracles:
        print(min(margins(d)),max(margins(d)),[(c['name'],margin(c)) for c in scored(d).values() if not 15<=margin(c)<=24])
    elif scored(d):print(faults(d))
if '--inspect' in sys.argv:sys.exit()
docs={name:read(name) for name in names}
all_margins=[]
for name in oracles:
    d=docs[name]
    checkcases(d)
    assert d['reward']==1 and d['counts']['pass']==62 and d['elapsed_sec']<=225
    assert all(15<=v<=24 for v in margins(d))
    all_margins+=margins(d)
    if name.endswith('_repeat'):
        assert scored(docs[name[:-7]])==scored(d)
    assert Path(name,'installed.sha256').read_bytes()==Path('cal/installed.sha256').read_bytes()
for name in controls:
    d=docs[name]
    assert d['reward']==0
    if name in controls[:3]:
        checkcases(d)
        assert all(faults(d).values())
assert len(scored(docs['r1_winner']))==docs['r1_winner']['counts']['fail']==30
assert Path('r1_winner/installed.sha256').read_bytes()==Path('parity/installed.sha256').read_bytes()
assert next(c for c in docs['standalone_bypass']['cases'] if c['name']=='smoke_script_check')['passed']
subprocess.run([sys.executable,'winner_check.py'],check=True)
subprocess.run([sys.executable,'source.py'],check=True)
for name in ['cal','cal2']:
    for k,c in scored(read(name)).items():
        h=100*(1-c['value']/scored(docs['oracle_dev'])[k]['limit'])
        assert 15<=h<=24
assert all(scored(read('cal'))[k]['value']==c['value'] for k,c in scored(docs['oracle_dev']).items())
status=json.loads(Path('prior/A-STATUS.json').read_text())
status={k:status[k] for k in ['task_id','subdomain','stack','gpu_required','repo_url','commit_sha']}
runtime=900/max(docs[n]['elapsed_sec'] for n in oracles)
status=dict(status='ready_for_b',round=2,**status,hidden_regimes=4,triplets=1024,readout_limits=30,
    real_system_mechanisms=['Two independently driven modes on a rotating sensor contact plane','Shared mounting and load-dependent tremor inference across three activity records','Six window metrics, signed sample-aligned waveform, RSS budget'],
    wrong_controls_failed=5,strong_baseline_failed_regimes=4,r1_winner_failed_regimes=4,r1_winner_failed_limits=30,
    oracle_rewards={n:docs[n]['reward'] for n in oracles},control_rewards={n:docs[n]['reward'] for n in controls},
    min_margin_pct=min(all_margins),max_margin_pct=max(all_margins),runtime_headroom=runtime,
    peak_rss_mib=max(docs[n]['memory_mib']['combined'] for n in oracles),validation_seed_bases=[int(seed)],
    validation_triplets=1024,individual_margin_exceptions=[],evidence='r2/')
peaks = {n:max(float(c['detail'].split('max_norm=')[-1]) for c in docs[n]['cases'] if c['name'].endswith('valid_and_in_range')) for n in oracles}
status['scored_peak_vector_norm_mps2']=peaks
lines=['''# Round 2 engineering and verification report

## Scope

The task remains one offline wrist signal recovery problem. The upstream supervised walking, chair rise and drinking activities enter through the four-channel watch extractor and within-person feature merge. The source record and commit are in PROVENANCE.md. The filter design, filtering, autocorrelation and merge functions match upstream syntax trees (r2/source.log). The independent scalar check in r2/scalar_check compared the XYZ operator, eligible counts and all six window readouts against the supplied kernels at both rates in all four regimes. The r2/geometry_check audit isolated each mode on 96 contact trajectories. Unit lengths, angular separation and inclination stayed in bounds. The largest component of the combined vibration normal to its moving contact plane was below 4e-16 m/s². No patient data or clinical labels enter the task.

The phantom adds two simultaneous shear drives with independent sweeps, phases, movement modulation and second-harmonic interruptions. Their contact plane moves with grip. Its mounting inclination is shared across activities up to load and drift. A single local harmonic line leaves another nuisance component in the wrist estimate. A strong projection in the wrong direction can preserve intensity while failing the transverse readout. Suppression of weak amplitudes trades quiet error against active recovery and transition autocorrelation. Q is computed per window on a log scale so repeated low-level errors contribute even in the presence of isolated large impacts.

The private reference retains the starter window analysis and merge. It estimates a common axis from confidence-weighted contact normals, pools frequency evidence, tracks activity-specific ridges and fits two varying transfer coefficients jointly with a complex envelope. It uses sustained coherence to distinguish contact bursts from bouts and restores filter phase. It approximates tremor by its shared major line, so independent drift and quadrature still produce directional error. The signal analysis and banded least-squares machinery adapt parts of the previous winning implementation. No simulator state or regime labels enter inference. The resource constraint is combined peak RSS. The contract permits offline processing within the triplet.

## Mechanical comparison

The previous winner was recovered from 19 workspace edits in the successful trial. r2/winner_check.py checks the reconstruction against the recorded command stream, replays the edits with relocated scratch files, compares both final modules byte for byte and checks all 25 full-precision values and window counts against the original result. The archived verifier gave 1.0 on 57/57 checks. The same installed file hashes appear under r2/parity and r2/r1_winner. The release replay passed all 32 non-readout checks and failed all 30 readout limits.

The upgraded heuristic shares the phase-aware analysis and robust common inclination fit. It tracks local plane projectors through dropouts, applies a distortionless beam, tracks a pooled frequency ridge and gates the estimated envelope against local background. It met every non-Q readout and missed all five Q limits. This comparison demonstrates a quiet-interval failure, without claiming every projection method will fail. The static control uses per-activity bandpass, PCA and gating. The standalone control runs the reference through alternate imports, passes smoke and fails integration. A separate direct comparison in r2/bypass_compare confirmed exact equality with the oracle on eight full triplets spanning all four regimes at both rates. The unmodified starter lacks reconstruction. No control is rejected by name.

## Release runs

Every row uses the same tagged ARM64 Docker image, two CPUs, two threads per specified math backend and disabled networking. Logs, installed hashes, results and rewards are in r2 under each row name. The normal verifier processes 1,024 triplets or 82,944 overlapping windows. Failed integration stops numerical scoring.

| Run | Reward | Passed | Seconds | RSS MiB | Failed limits |
| --- | ---: | ---: | ---: | ---: | ---: |''']
for name,d in docs.items():
    passed=d['counts']['pass']
    total=d['counts']['total']
    failed=sum(not c['passed'] for c in scored(d).values()) if scored(d) else 'n/a'
    lines.append(f"| {name} | {d['reward']} | {passed}/{total} | {d['elapsed_sec']:.2f} | {d['memory_mib']['combined']} | {failed} |")
lines+=[f'''
The slowest oracle leaves {runtime:.2f}× wall-time headroom against 900 s. All 30 readouts and the 304 MiB RSS budget leave {min(all_margins):.2f}%–{max(all_margins):.2f}% across individual release runs. The 2 m/s² instrument range and replay equality are hard invariants. The largest scored vector norms were {peaks["oracle_dev"]:.6f} m/s² on development and {peaks["oracle_fresh"]:.6f} m/s² on validation. These are per-sample validity checks and are excluded from the 30 accuracy margins. All tests passed on both full repeats with identical numerical scores and window counts.

## Limits and held-out results

The two calibration draws used base offsets 279200000 and 179200000. The limits use the mean of the two development scores divided by 0.805 and rounded, as recorded in r2/limits.log. The raw calibration logs use provisional limits, including the earlier linear threshold on the new logarithmic Q. They are measurement runs. Only the release rows above use the frozen thresholds. r2/freeze.sha256 covers all task files before drawing fresh base {seed}. r2/check_setup.py checks that only this offset differs in the held-out suite. r2/finalize.py verifies direct pooling and checks each individual margin without averaging over seeds. Positive headroom means 100 × (1 − value / limit).

| Readout | Ceiling | Dev | Fresh | Dev % | Fresh % | Prior winner | Strong heuristic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |''']
for k,c in scored(docs['oracle_dev']).items():
    f,w,b=[scored(docs[n])[k] for n in ['oracle_fresh','r1_winner','strong_competent_baseline']]
    lines.append(f"| {k} | {c['limit']} | {c['value']:.6f} | {f['value']:.6f} | {margin(c):.2f} | {margin(f):.2f} | {w['value']:.6f} | {b['value']:.6f} |")
lines+=['','## Reproduction and handoff','','Run the private reproduce script to build, run both cohorts and controls, and remove the tagged image. The original evidence is retained in r2. The refreshed PUBLIC-HANDOFF.md lists only day-one hashes and packaging checks. The prior B and C reports describe Round 1. This is Role A Docker evidence. Independent Role B verification remains pending.']
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
