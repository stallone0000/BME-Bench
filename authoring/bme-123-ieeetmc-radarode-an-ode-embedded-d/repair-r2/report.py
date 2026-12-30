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
    trial,=(D/'native-final'/('r2-'+name)).glob('bme-*/result.json')
    info=load(trial)
    assert info['exception_info'] is None
    return results(trial.parent/'verifier',score),info['task_checksum']
def metrics(d,r):
    return d['families'][r]['means']
def margins(d):
    return {(r,x):100*(1-metrics(d,r)[x]/lim) for r,vals in limits.items() for x,lim in vals.items()}
def pair(n1,n2):
    first,second=docker(n1),docker(n2)
    assert first['prediction_sha256']==second['prediction_sha256']
    assert all(metrics(first,r)==metrics(second,r) for r in limits)
    return first,second

def combine(panels):
    summary={}
    for r in limits:
        counts=[p["families"][r]["n_sessions"] for p in panels]
        summary[r]=dict(n_sessions=sum(counts),means={
            x:sum(n*metrics(p,r)[x] for n,p in zip(counts,panels))/sum(counts)
            for x in axes})
    return dict(families=summary)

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

dev=pair("dev1","dev2")
fingerprint=bytes.fromhex(sha(D/'before-worker-fix.sha256'))
seeds=[int.from_bytes(fingerprint[i:i+4],"big") for i in (0,4,8)]
assert seeds==[3578802417,1741240232,1852800986]
def source_tree(root):
    return {file.relative_to(root).as_posix():file.read_bytes() for file in root.rglob('*') if file.is_file()}
expected=source_tree(T/'tests')
for i,master in enumerate(seeds):
    clone=source_tree(D/f'holdout{i}-tests')
    clone['verify_blind.py']=clone['verify_blind.py'].replace(f'BASE_SEED = {master}'.encode(),b'BASE_SEED = 719483621')
    assert clone==expected
parts=[pair(f"h{i}a",f"h{i}b") for i in range(3)]
ind=[combine(group) for group in zip(*parts)]
assert margins(ind[0])==margins(ind[1])
for d in [dev[0],ind[0]]:
    print(min(margins(d).values()),max(margins(d).values()))
    assert min(margins(d).values())>=15 and max(margins(d).values())<=24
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
rows=[]
for label,key,key2,ref in [('Development','dev','dev',dev[0]),('H0','h0','holdout0',parts[0][0]),('H1','h1','holdout1',parts[1][0])]:
    for suffix,folder in [('first','repeat-'+key),('repeat','locked-'+key2)]:
        d=results(D/folder,1.)
        assert d['prediction_sha256']==ref['prediction_sha256']
        assert margins(d)==margins(ref)
        rows.append((label+' '+suffix,d))
rows.extend([('H2 first',parts[2][0]),('H2 repeat',parts[2][1])])
for name,prev in list(controls.items()):
    d=results(D/('locked-'+name),0.)
    assert prev.get("prediction_sha256")==d.get("prediction_sha256")
    assert prev['counts']==d['counts']
    assert all(metrics(prev,r)==metrics(d,r) for r in limits)
    controls[name]=d
strong=controls['strong_competent_baseline']
rows.append(('Harbor oracle',oracle))
assert all(d['counts']['pass']==96 for _,d in rows)
slowest=max(d['runtime_sec'] for _,d in rows)
peak=max(d['max_rss_mib'] for _,d in rows)
assert peak<3072 and slowest*4<=1000
lo=min(min(margins(d).values()) for d in [dev[0],ind[0]])
hi=max(max(margins(d).values()) for d in [dev[0],ind[0]])
memory={p.parent.name:int(p.read_text().splitlines()[-1]) for pattern in ['final-*/docker.log','repeat-*/docker.log'] for p in D.glob(pattern)}
assert max(memory.values())<3*1024**3
text=f"""# Round 2 engineering handoff

Task `{A.name}` is ready for independent Role B verification. The prior approval and failed blind replay describe earlier snapshots. The new Harbor checksum is `{h}`.

## What changed

* The old instrument applied a first difference and fixed linear memory. The installed heads already represented a later model. I recovered the interrupted authoring run's forward model, removed its experiment code, and integrated it in `tests/phantom.py` with Role B's regime layout and master seed. The contract now specifies the exact transform, DC and Nyquist treatment, tap crop, drift and state carry, pilot coding, noise and burst laws, dual reflections and pacing. The forward model evaluates drift at every true packet center. Interpolation across drift nodes is an approximation used only for inference.
* The verifier stages the two edits with protected sources. A clean fork server starts each worker without session truth. Only the current acquisition goes over the pipe. The parent copies each fixed-shape result before sending the next epoch. It tests replay and prefix invariance on full simulated acquisitions. The image includes one unscored interface check on arbitrary noise. All scoring fixtures remain private.
* The two cleaned decoder heads estimate temporal features and mechanical state. Pilot calibration jointly estimates gain, delay and phase while rejecting interference. Spatial and spectral noise estimates separate four shared modes, two driven-only modes and receiver bursts. Matched pulses and ordered beat paths initialize an interval-dependent nonlinear fit with orientation, six drift coefficients, coupled echo pairs and cross-boundary state. The reference re-estimates noise and echoes from residuals and revisits ambiguous beats. A final epoch-local timing update detects a narrow alternating interval phase, conditions its pair differences on a uniform interval prior with Gaussian timing uncertainty, and uses disagreement with same-parity morphology to identify a displaced endpoint. The mechanical filter carries the joint packet fit. No family label is exposed. It does not access the grader, seeds, target rows or other sessions.
* The trusted readout applies the pinned upstream PQRST oscillator to both populations, with 199 Euler updates per row and interval-based waveform assembly over all four epochs. The 50-channel 200 Hz input and two mechanical packets follow the signal model. See PROVENANCE.md for scope and exact sources. The simulation makes no clinical performance claim.

## Worker lifecycle and numerical checks

The first two H2 runs each lost one worker exit status after it returned its data. The affected families differed. Concurrent Python process startup and join could both read the fork server status pipe. A lock now serializes process start, join and close while inference remains parallel. No error is waived. See `process-lock.diff` and `before-lock`. The generation, numerical reduction, limits, estimator and inputs are unchanged. The lock was active for all results in the run and control tables, including both native trials. Development, H0, H1 and the controls initially ran on the same inputs and limits before locking. All repeated predictions match exactly. The independent seeds remain tied to the manifest before this change.

`repair-r2/final-audit.log` records byte equality of all six reference modules with the starter, the successful smoke, exact equality to 81 × 200 upstream outputs before and after installation, all 78 public limits, full-spectrum receiver checks and a 16-session independent mechanics check. The latter covered 768 beats, 317 echo pairs and 48 boundary transitions. The numerical comparison of batched and single-session rendering was exact. The archived winner matches Role B's two recovered files byte for byte.

## Calibration and reproducibility

The initial 13 × 6 grid came from eight calibration panels of 160 sessions each (`calibration_r2_results.json`, excluding exploratory late-only metrics). The first validation runs tightened waveform and morphology targets from 20% to 19.5%, with row targets of 18% for Recovery and 19% for Long dense. The archived first revision passed every accuracy test. However, its subsequent panel 1889963327 had 11.50% reserve on Alternans RR and an isolated 217.94 ms displacement. I treated that as a development failure and added the alternating-pair update to **both** the reference and the strong baseline.

Development now includes master seeds 719483621 (Role B's original seed), 3452364507, 1311096215 and 1889963327. `inspect_estimates.py` and `assess.py` record the original fits and apply the final output correction independently of scoring. The exact final task runs on 719483621. For each axis and regime let m and M be the smallest and largest corrected panel means. `tighten.py` uses the minimum of the earlier ceiling, (m+M)/1.60 and m/0.762, rounded to four significant figures. This centers the observed extremes at 20% reserve and limits excess slack. 59 ceilings tightened and 19 stayed unchanged.

The independent stress suite comprises three new balanced panels of 160 sessions. I fixed all three seeds from the first three big-endian 32-bit words of SHA-256 of `before-worker-fix.sha256` after freezing the task physics, solver and limits. `holdout.py` reproduces H0, H1 and H2 with seeds {seeds[0]}, {seeds[1]} and {seeds[2]}. Each is a separate complete verifier run. The 480-session stress scores weight the unrounded panel means by their regime counts, as for a single concatenated suite. Each panel earned reward 1.0 twice. The panel-level ranges below show sampling variation. The 1,120 session seeds are distinct and disjoint from the eight initial calibration panels. The cloned verifier folders differ only by master seed. No holdout enters the reference, calibration or selection of limits.

Runs use the authorized ARM64 image, no network, two CPUs, 4096 MiB and single-threaded math. The optional GPU was unnecessary. Times below are grader elapsed seconds. RSS is peak session-worker MiB. Maximum whole-container cgroup usage over all recorded final Docker runs was {max(memory.values())/1024**2:.1f} MiB. I increased the verifier timeout from 600 s to 1,000 s after the shared host slowed under competing workloads. An earlier replay under concurrent load took 140.96 s after one at 71.918 s on the same panel. The 980 s watchdog precedes the outer timeout. The budget is {1000/slowest:.2f}× the slowest listed oracle run. Runtime has no score weight. Every accuracy headroom below is 100 × (1 − unrounded mean / limit). Discrete requirements are pass/fail.

"""
text+=table(['Run','Reward','Checks','Seconds','RSS MiB','Smallest %','Largest %'],[(label,'1.0',str(d['counts']['pass'])+'/96',d['runtime_sec'],d['max_rss_mib'],f'{min(margins(d).values()):.3f}',f'{max(margins(d).values()):.3f}') for label,d in rows])
outside=[]
for i,(a,b) in enumerate(parts):
    for (reg,ax),pct in margins(a).items():
        if not 15<=pct<=24:
            outside.append([f'H{i}',reg,ax,f'{pct:.3f}'])
text+='### Variation across individual holdout panels\n\nThe stress comparison uses all 480 sessions. At the 160-session panel level the following cells fall outside the 15–24% design range. All meet the published pass criteria. These observations are retained without further fitting.\n\n'
text+=table(['Panel','Regime','Axis','Headroom %'],outside)
text+=table(['Run','Source','Interface and replays','Valid sessions','Separation','Memory'],[(label,d['families']['source_integrity']['pass'],d['families']['interface_and_determinism']['pass'],d['cases'][15]['detail'],d['cases'][16]['detail'].replace(';',','),d['cases'][17]['passed']) for label,d in rows])
text+=f"""The 7,680 rows in each 160-session panel agree byte for byte between repeats. Native Harbor 0.28.0 matched the development digest. Its nop trial passed {nop['counts']['pass']}/96 and earned 0.0. Both trial exception fields are null.

"""
text+=table(['Panel','Prediction SHA-256'],[(k,d['prediction_sha256']) for k,d in [('Dev',dev[0])]+[(f'H{i}',a) for i,(a,b) in enumerate(parts)]])
text+="""
## Error means and headroom

Units are ms for R, RR and T, mV for Wave and Cycle and a fraction for Peak. Each cell shows the mean followed by headroom in percent. The limits are in the contract and the exact scores in the receipts.

"""
for name,d in [('Development, 160 sessions',dev[0]),('Independent, 480 sessions',ind[0])]:
    text+='### '+name+'\n\n'
    text+=table(['Regime','Sessions',*axes],[[r,d['families'][r]['n_sessions'],*[f"{metrics(d,r)[x]:.7g} / {margins(d)[r,x]:.2f}%" for x in axes]] for r in limits])
diagnostics=load(D/'estimates/analysis.json')
text+='### Calibration panel checks\n\nThe unrefined Alternans RR on 1889963327 was ' + str(round(load(D/'prior/final-blind1/results.json')['families']['Alternans']['means']['RR'],5)) + ' ms. The revised fit on those acquisitions gave ' + str(round(diagnostics['1889963327']['Alternans']['RR'],5)) + ' ms. These data became development data when the low reserve was diagnosed.\n\n'
calrows=[]
for sd,panel in diagnostics.items():
    if sd=='719483621':
        assert all(abs(panel[r][x]-metrics(dev[0],r)[x])<1e-10 for r in limits for x in axes)
    hs=[100*(1-panel[r][x]/limits[r][x])for r in limits for x in axes]
    assert min(hs)>=15 and max(hs)<=24
    calrows.append([sd,f'{min(hs):.3f}',f'{max(hs):.3f}'])
text+=table(['Calibration seed','Smallest %','Largest %'],calrows)
text+='## Development controls\n\n'
text+=table(['Candidate','Reward','Checks','Limits','Seconds',*axes],[[name,'0.0',str(d['counts']['pass'])+'/96',str(sum(d['families'][r]['pass'] for r in limits))+'/78',d['runtime_sec'],*pooled(d)] for name,d in controls.items()])
text+=f"""The untouched starter and separate predictor leave the two required methods unimplemented. A dash means no valid session output. The static control calibrates the pilots and uses memoryless inversion. An additional classical tracker with covariance whitening, dynamic programming, fractional packet fitting and state recovery missed all 78 limits even on the looser initial grid (see `classical_tracker/results.json`). The archived Round 1 winning edits previously earned 1.0. In the final replay the same two files produced valid predictions on 160 sessions and failed all 78 limits.

The strongest control uses the same pilot and noise front end as the reference, then a constrained joint fit of drift, all beats, paired reflections and mechanics with line search and up to eight Gauss–Newton iterations. It applies the same final alternating-interval correction as the oracle. It holds the initial spectral model and echo assignments fixed. It satisfies all structural requirements and misses at least two axes in {strong_count} non-pooled regimes. The following table gives its actual means.

"""
text+=table(['Regime',*axes,'Failed axes'],[[r,*numbers(strong,r),', '.join(failed[r]) or '—'] for r in limits])
text+='## Evidence\n\nSee `repair-r2/freeze.sha256` for every task file and PUBLIC-HANDOFF.md for the 12 public hashes. `repair-r2/run.sh` runs the chosen candidate from a fresh temporary container. Folders `repeat-{dev,h0,h1}` and `locked-{dev,holdout0,holdout1}` record two passes on development, H0 and H1. H2 uses `final-h2a` and `final-h2b`. Controls use `locked-<candidate>`. Each contains results.json, reward.txt and docker.log. The native trials are in `repair-r2/native-final`. Earlier receipts are retained for history. The task has no identifying citations, links, personal or host identifiers, mirrors, symlinks or archives.\n'
(A/'A-REPORT.md').write_text(text)
status=dict(status='ready_for_b',task_id=A.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],round=2,
real_system_mechanisms=['Switched receiver phase and fractional delay calibration with spatial drift','Spectral motion suppression and paired vibration echo separation','Interval-dependent nonlinear load and filling memory across acquisitions','Upstream PQRST ODE with interval-coupled waveform assembly'],
wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(bool(v) for v in failed.values()),strong_baseline_multiaxis_failed_regimes=strong_count,strong_baseline_failed_limits=sum(map(len,failed.values())),r1_winner_reward=0.0,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,harbor_task_checksum=h,oracle_verify_sec=oracle['runtime_sec'],max_oracle_worker_rss_mib=peak,max_container_peak_bytes=max(memory.values()),development_headroom_pct=[round(min(margins(dev[0]).values()),4),round(max(margins(dev[0]).values()),4)],independent_oracle_verified=True,independent_verification_scope='Role A frozen unseen-seed replay',independent_headroom_pct=[round(min(margins(ind[0]).values()),4),round(max(margins(ind[0]).values()),4)],independent_panel_ranges_pct=[[round(min(margins(a).values()),4),round(max(margins(a).values()),4)] for a,b in parts],headroom_pct=[round(lo,4),round(hi,4)],hidden_sessions=160,limits_passed=78,total_hidden_cases=96,deterministic_replays={'development':2,'independent':2},independent_sessions=480,independent_panel_seeds=seeds,manifest_sha256=sha(D/'freeze.sha256'),handoff_sha256=sha(A/'PUBLIC-HANDOFF.md'))
(A/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
