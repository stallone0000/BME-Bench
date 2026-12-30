"""Check receipts and rebuild the private handoff after final verification."""
import json, hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
A=D.parent
T=A.parents[1]/'tasks'/A.name
seed=json.loads((A/'seed_spec.json').read_text())
limits=json.loads((T/'tests/limits.json').read_text())
axes=list(limits['Pooled'])
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_text())
def results(dir,score):
    obj=load(dir/'results.json')
    assert float((dir/'reward.txt').read_text())==score,dir
    assert obj['counts']['total']==96
    for reg,expected in limits.items():
        measured=obj['families'][reg]
        for axis,bound in expected.items():
            assert measured['limits'][axis]==bound,dir
    return obj
def docker(name,score=1.):
    return results(D/('final-'+name),score)
def native(name,score):
    trial,=(D/'native'/('r2-'+name)).glob('bme-*/result.json')
    info=load(trial)
    assert info['exception_info'] is None
    return results(trial.parent/'verifier',score),info['task_checksum']
def metrics(d,r):
    return d['families'][r]['means']
def margins(d):
    return {(r,x):100*(1-metrics(d,r)[x]/lim) for r,vals in limits.items() for x,lim in vals.items()}
def pair(name):
    first,second=[docker(name+str(i)) for i in (1,2)]
    assert first['prediction_sha256']==second['prediction_sha256']
    if name!='blind': assert first['prediction_sha256']==load(D/(name+'1')/'results.json')['prediction_sha256']
    assert all(metrics(first,r)==metrics(second,r) for r in limits)
    assert min(margins(first).values())>=15 and max(margins(first).values())<=24
    return first,second
def cells(seq):
    return '| '+' | '.join(str(x) for x in seq)+' |\n'
def table(headers,rows):
    return cells(headers)+cells(['---']*len(headers))+''.join(cells(row) for row in rows)+'\n'
def numbers(d,r):
    return ['—' if v is None else f'{v:.7g}' for v in metrics(d,r).values()]
def misses(d):
    return {r:[x for x in axes if metrics(d,r)[x] is not None and metrics(d,r)[x]>limits[r][x]] for r in limits}
def pooled(d):
    return numbers(d,'Pooled')
def checksum_check():
    for line in (D/'freeze.sha256').read_text().splitlines():
        h,p=line.split('  ')
        assert sha(T/p)==h,p
    for line in (D/'public.sha256').read_text().splitlines():
        assert line in (A/'PUBLIC-HANDOFF.md').read_text()
checksum_check()

dev=pair('dev')
stress=pair('stress')
assert int(sha(D/'freeze.sha256')[:8],16)==int((D/'blind.seed').read_text())==1889963327
ind=pair('blind')
oracle,h=native('oracle',1.)
nop,h2=native('nop',0.)
assert h==h2 and oracle['prediction_sha256']==dev[0]['prediction_sha256']
controls={name:docker(name,0.) for name in ('nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','r1_winner')}
strong=controls['strong_competent_baseline']
failed=misses(strong)
strong_count=sum(len(v)>=2 for r,v in failed.items() if r!='Pooled')
assert strong_count>=4
assert all(len(v)==6 for v in misses(controls['r1_winner']).values())
assert controls['r1_winner']['prediction_sha256']==load(D/'preliminary/r1_winner/results.json')['prediction_sha256']
assert len(limits)*len(axes)==78
rows=[('Development 1',dev[0]),('Development 2',dev[1]),('Stress 1',stress[0]),('Stress 2',stress[1]),('Independent 1',ind[0]),('Independent 2',ind[1]),('Harbor oracle',oracle)]
slowest=max(d['runtime_sec'] for _,d in rows)
peak=max(d['max_rss_mib'] for _,d in rows)
assert peak<3072 and slowest*4<=1000
lo=min(min(margins(d).values()) for _,d in rows)
hi=max(max(margins(d).values()) for _,d in rows)
memory={p.parent.name:int(p.read_text().splitlines()[-1]) for p in D.glob('final-*/docker.log')}
assert max(memory.values())<3*1024**3
text=f"""# Round 2 engineering handoff

Task `{A.name}` is ready for independent Role B verification. The prior approval and failed blind replay describe earlier snapshots. The new Harbor checksum is `{h}`.

## What changed

* The old instrument applied a first difference and fixed linear memory. The installed heads already represented a later model. I recovered the interrupted authoring run's forward model, removed its experiment code, and integrated it in `tests/phantom.py` with Role B's regime layout and master seed. The contract now specifies the exact transform, DC and Nyquist treatment, tap crop, drift and state carry, pilot coding, noise and burst laws, dual reflections and pacing. The forward model evaluates drift at every true packet center. Interpolation across drift nodes is an approximation used only for inference.
* The verifier stages the two edits with protected sources. A clean fork server starts each worker without session truth. Only the current acquisition goes over the pipe. The parent copies each fixed-shape result before sending the next epoch. It tests replay and prefix invariance on full simulated acquisitions. The public noise smoke is unscored. Only one arbitrary-noise interface check enters the image. All scoring fixtures remain private.
* The two cleaned decoder heads estimate temporal features and mechanical state. Pilot calibration jointly estimates gain, delay and phase while rejecting interference. Spatial and spectral noise estimates separate four shared modes, two driven-only modes and receiver bursts. Matched pulses and ordered beat paths initialize an interval-dependent nonlinear fit with orientation, six drift coefficients, coupled echo pairs and cross-boundary state. The reference re-estimates noise and echoes from residuals and revisits ambiguous beats. It does not access the grader, seeds, target rows or other sessions.
* The trusted readout applies the pinned upstream PQRST oscillator to both populations, with 199 Euler updates per row and interval-based waveform assembly over all four epochs. The 50-channel 200 Hz input and two mechanical packets follow the signal model. See PROVENANCE.md for scope and exact sources. The simulation makes no clinical performance claim.

## Mechanical and numerical checks

`repair-r2/final-audit.log` records byte equality of all six reference modules with the starter, the successful smoke, exact equality to 81 × 200 upstream outputs before and after installation, all 78 public limits, full-spectrum receiver checks and a 16-session independent mechanics check. The latter covered 768 beats, 317 echo pairs and 48 boundary transitions. The numerical comparison of batched and single-session rendering was exact. The archived winner matches Role B's two recovered files byte for byte.

## Calibration and reproducibility

The earlier eight 160-session calibration panels are in `repair-r2/calibration_r2_results.json`. Only their 13 full-session regime means enter `calibrate.py`. The development seed is 719483621. A first stress panel (3452364507) found that a uniform 20% target left up to 24.18% on Reflection. I kept 20% for R, RR and T and tightened Wave, Cycle and Peak to 19.5% across all regimes. Each limit is the mean of the eight panel means divided by one minus its target, rounded to four significant figures. A second fresh panel (1311096215) showed a maximum of 25.10% on Recovery and 24.20% on Long dense. I tightened the entire Recovery row to an 18% calibration target and Long dense to 19%. Neither change relaxed a bound. The inference algorithm was fixed before either draw. Both panels were unseen by the solver, but their aggregate margins were used to tighten limits, so they are validation data for threshold selection. The final stress replay uses 3452364507.

I derived a further independent panel from the first eight hex digits of the SHA-256 of `freeze.sha256` after freezing the complete task. This gives seed 1889963327. Its sessions were unseen during calibration and validation. No panel was selected by score. All four sets of 160 session seeds are mutually disjoint and separate from the eight calibration panels. The private replay directories differ from the shipped tests only in the master seed.

Runs use the authorized ARM64 image, no network, two CPUs, 4096 MiB and single-threaded math. The optional GPU was unnecessary. Times below are grader elapsed seconds. RSS is peak session-worker MiB. Maximum whole-container cgroup usage over all recorded final Docker runs was {max(memory.values())/1024**2:.1f} MiB. I increased the verifier timeout from 600 s to 1,000 s after the shared host slowed under competing workloads. An earlier replay under concurrent load took 140.96 s after one at 71.918 s on the same panel. The 980 s watchdog precedes the outer timeout. The budget is {1000/slowest:.2f}× the slowest listed run. Runtime has no score weight. Every accuracy headroom below is 100 × (1 − unrounded mean / limit). Discrete requirements are pass/fail.

"""
text+=table(['Run','Reward','Checks','Seconds','RSS MiB','Smallest %','Largest %'],[(label,'1.0',str(d['counts']['pass'])+'/96',d['runtime_sec'],d['max_rss_mib'],f'{min(margins(d).values()):.3f}',f'{max(margins(d).values()):.3f}') for label,d in rows])
text+=table(['Run','Source','Interface and replays','Valid sessions','Separation','Memory'],[(label,d['families']['source_integrity']['pass'],d['families']['interface_and_determinism']['pass'],d['cases'][15]['detail'],d['cases'][16]['detail'].replace(';',','),d['cases'][17]['passed']) for label,d in rows])
text+=f"""All 7,680 rows on each panel agree byte for byte between replays. Development prediction SHA-256 is `{dev[0]['prediction_sha256']}`, stress SHA-256 is `{stress[0]['prediction_sha256']}` and independent SHA-256 is `{ind[0]['prediction_sha256']}`. Native Harbor 0.28.0 produced the development digest. Its nop trial passed {nop['counts']['pass']}/96 and earned 0.0. Both trial exception fields are null.

## Error means and headroom

Units are ms for R, RR and T, mV for Wave and Cycle and a fraction for Peak. Each cell gives mean / headroom in percent. The limits are in the contract and the exact scores in the receipts.

"""
for name,d in [('Development',dev[0]),('Stress',stress[0]),('Independent',ind[0])]:
    text+='### '+name+'\n\n'
    text+=table(['Regime','Sessions',*axes],[[r,d['families'][r]['n_sessions'],*[f"{metrics(d,r)[x]:.7g} / {margins(d)[r,x]:.2f}%" for x in axes]] for r in limits])
extra=[load(D/('final-independent'+str(i))/'results.json') for i in [1,2]]
assert extra[0]['prediction_sha256']==extra[1]['prediction_sha256']
assert all(margins(x)==margins(extra[0]) for x in extra)
assert min(margins(extra[0]).values())>=15 and max(margins(extra[0]).values())<=24
text+="### Additional validation panel\n\nBoth runs on 1311096215 earned 1.0 before the final tightening. The table applies the published limits to the unrounded Docker means from `final-independent1` and `final-independent2`. Both runs had the same prediction digest, `"+extra[0]['prediction_sha256']+"`.\n\n"
text+=table(['Regime','Sessions',*axes],[[r,extra[0]['families'][r]['n_sessions'],*[f"{metrics(extra[0],r)[x]:.7g} / {margins(extra[0])[r,x]:.2f}%" for x in axes]] for r in limits])
text+='## Development controls\n\n'
text+=table(['Candidate','Reward','Checks','Limits','Seconds',*axes],[[name,'0.0',str(d['counts']['pass'])+'/96',str(sum(d['families'][r]['pass'] for r in limits))+'/78',d['runtime_sec'],*pooled(d)] for name,d in controls.items()])
text+=f"""The untouched starter and separate predictor leave the two required methods unimplemented. A dash means no valid session output. The static control calibrates the pilots and uses memoryless inversion. An additional classical tracker with covariance whitening, dynamic programming, fractional packet fitting and state recovery missed all 78 limits even on the looser initial grid (see `classical_tracker/results.json`). The archived Round 1 winning edits previously earned 1.0. In the final replay the same two files produced valid predictions on 160 sessions and failed all 78 limits.

The strongest control uses the same pilot and noise front end as the reference, then a constrained joint fit of drift, all beats, paired reflections and mechanics with line search and up to eight Gauss–Newton iterations. It holds the initial spectral model and echo assignments fixed. It satisfies all structural requirements and misses at least two axes in {strong_count} non-pooled regimes. The following table gives its actual means.

"""
text+=table(['Regime',*axes,'Failed axes'],[[r,*numbers(strong,r),', '.join(failed[r]) or '—'] for r in limits])
text+='## Evidence\n\nSee `repair-r2/freeze.sha256` for every task file and PUBLIC-HANDOFF.md for the 12 public hashes. `repair-r2/run.sh` runs the chosen candidate from a fresh temporary container. `final-*/results.json`, reward files and Docker logs record the measured outcomes. The native trials are in `repair-r2/native`. Earlier receipts are retained for history. The task has no identifying citations, links, personal or host identifiers, mirrors, symlinks or archives.\n'
(A/'A-REPORT.md').write_text(text)
status=dict(status='ready_for_b',task_id=A.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],round=2,
real_system_mechanisms=['Switched receiver phase and fractional delay calibration with spatial drift','Spectral motion suppression and paired vibration echo separation','Interval-dependent nonlinear load and filling memory across acquisitions','Upstream PQRST ODE with interval-coupled waveform assembly'],
wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong_count,strong_baseline_failed_limits=sum(map(len,failed.values())),strong_baseline_total_failed_regimes=sum(bool(v) for v in failed.values()),r1_winner_reward=0.0,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,harbor_task_checksum=h,oracle_verify_sec=oracle['runtime_sec'],max_worker_rss_mib=peak,max_container_peak_bytes=max(memory.values()),headroom_pct=[round(lo,4),round(hi,4)],hidden_sessions=160,limits_passed=78,total_hidden_cases=96,deterministic_replays={'development':2,'stress':2,'independent':2},manifest_sha256=sha(D/'freeze.sha256'),handoff_sha256=sha(A/'PUBLIC-HANDOFF.md'))
(A/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
