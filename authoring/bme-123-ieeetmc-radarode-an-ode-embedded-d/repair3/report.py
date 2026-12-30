from stats import *
import re,os
os.chdir(Path(__file__).resolve().parent)
suites=['dev','fresh','holdout']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
strong=controls[-1]
def recs(n):
    return [c for c in data(n)['cases'] if 'errors' in c]
def failed(n):
    return [k for k,v in data(n)['families'].items() if not v and k not in ('execution','sources','pooled')]
assert recs('before')==recs('batch_check')
lines=[]
def put(s=''):lines.append(s)
def table(headers,rows):
    put('| '+' | '.join(headers)+' |')
    put('|'+'---|'*len(headers))
    for row in rows:put('| '+' | '.join(map(str,row))+' |')
    put()
put("""# Paired chest sensing and ECG reconstruction

## Reproduction and repair

Replay of the original solution against the verified blind3 manifest reproduced the four shortfalls. The simulator, all 108 recordings, fixed source files, ordinal matching, readout and per-record metrics are unchanged. The reference now uses curvature-weighted robust harmonic regression across beats to estimate viewing angle from the two packet likelihoods. Frequency, phase and amplitude come from the recording. A poor periodic fit falls back to locally smooth orientation. There is no access to truth, seed or regime. The estimates improve all five pooled errors on the original data.

The decoder estimates receiver variances and common motion from quiet data, downweights short bursts and scores fractional packet shifts with time-dependent precision matrices. Count-constrained path selection links primary and closure evidence. The second head separates delayed returns from the closure by alternating subtraction and refitting, estimates shared orientation, then converts the two amplitudes and lag into contraction, duration and electrical timing. The fixed numerical readout applies the upstream parameter conversion, signed phase offsets and 199 Euler updates to each initial state. The verifier renders both estimate and truth. Interval-dependent interpolation couples adjacent beats and short intervals increase sensitivity to timing in the voltage trace.

The original upstream bodies and shipped implementation yielded bitwise identical 81 by 200 trajectories in Docker. Batching independent ODE rows by regime reproduced every original per-record measurement and corruption check exactly. See repair3/equivalence.log, before and batch_check. Source prefixes and fixed modules are verified before two PyTorch heads run in an unprivileged child per record. Only their dense output goes back to the parent. Arbitrary native code is outside the protection provided by Python audit hooks.

## Calibration

The first trial improved the fast-rate mean to 0.0133104 mV, still above the old 15% target. We recalibrated both sets of ceilings, retaining the pooled ECG ceiling. Weak coupling on a second seed set informed the final regime ceilings. To protect individual beats we tightened the maximum timing error from 16 to 5.25 ms and peak discrepancy from 16% to 6.5%. Separation remains 450 ms. These are engineering tolerances for a calibrated phantom. No patient performance is implied.

The dev suite uses Role B’s 905017. The fresh calibration suite uses 76132941. The holdout uses 319765807, selected after calibration. Only the seed changes. Each suite has 12 regimes of nine recordings with 32 beats each. The table uses ms for R, RR and T and mV for wave and cycle. Margins equal 100 times one minus error divided by limit. Each regime shares the same five caps, so the binding regime for each metric is the row with the largest error. Easier rows have additional room.
""")
def fmt(c):return f"{c['value']:.9g} ({margin(c):.3f}%)"
allm=[metrics(s+'1') for s in suites]
table(['Axis','Old limit','Old oracle','New limit','Dev','Fresh','Holdout','Strong'],[
 [k,metrics('before')[k]['limit'],fmt(metrics('before')[k]),v['limit'],*[fmt(m[k]) for m in allm],f"{metrics(strong)[k]['value']:.9g}"] for k,v in allm[0].items() if 'pooled/' in k or k=='tachy/wave'])
put('## Docker execution\n')
runs=[s+i for s in suites for i in '12']+controls
rows=[]
for n in runs:
    c=data(n)['counts']
    log=Path(n,'log').read_text()
    mins,sec=re.search(r'real\s+(\d+)m([.\d]+)s',log).groups()
    elapsed=int(mins)*60+float(sec)
    peak=int(re.search(r'(?m)^([0-9]{7,})$',log)[1])
    reward=Path(n,'reward.txt').read_text().strip()
    assert reward==('0.0' if n in controls else '1.0')
    assert peak<3*2**30 and elapsed<120
    rows.append([n,reward,c['pass'],c['fail'],len(failed(n)) if recs(n) else 'stopped',elapsed,round(peak/2**20,2)])
table(['Run','Reward','Pass','Fail','Failed regimes','Seconds','Peak MiB'],rows)
for s in suites:
    assert Path(s+'1/results.json').read_bytes()==Path(s+'2/results.json').read_bytes()
put(f"""All paired results.json files were byte-identical. The 600 s Harbor budget gives {600/max(r[-2] for r in rows[:6]):.2f}× the slowest oracle time. The memory column uses cgroup memory.peak for the whole container. The ARM64 neuro-signal image ran offline with two CPUs, 3 GiB, no swap allowance above that cap and no GPU. The public smoke check passed.

The untouched starter and the independent predictor leave the mandatory heads unimplemented. The static estimator whitens and correlates the first vibration, then uses fixed lag and neutral shape. The strong estimator is the blind3 joint solver with covariance whitening, dual templates, a counted path, fractional fitting, reflected-packet pursuit and smoothed orientation. It failed {', '.join(failed(strong))}. Its failed pooled metrics were {', '.join(k.split('/')[1] for k,v in metrics(strong).items() if k.startswith('pooled/') and not v['pass'])}.

## Per-beat gates
""")
rows=[]
for n in [s+'1' for s in suites]+controls[2:]:
    r=recs(n)
    rows.append([n,sum(c['pass'] for c in r),max(c['max_r'] for c in r),min(c['min_gap'] for c in r),min(c['ratio'][0] for c in r),max(c['ratio'][1] for c in r)])
table(['Run','Records passing /108','Max R ms','Min gap ms','Min peak ratio','Max peak ratio'],rows)
put('The largest worst-regime margins outside the preferred range were dev RR at 27.208% and holdout ECG at 26.894%. Shared limits cover seed variation. The smallest margins across suites on those same regime gates were 18.464% and 18.839%. All pooled margins were between 18.32% and 20.32%.\n')
put('The strong control exceeded both the individual timing and peak-ratio limits in sweep, echo, collision and weak coupling. In combined disturbances only the peak ratio failed.\n')
put('## All continuous scores and margins\n')
table(['Axis','Limit','Dev','Fresh','Holdout','Strong'],[[k,v['limit'],*[fmt(m[k]) for m in allm],fmt(metrics(strong)[k])] for k,v in allm[0].items()])
put('From this private directory run `bash repair3/verify.sh` followed by `python3 repair3/report.py` and `python3 audit.py`. Remove the temporary image with `docker rmi -f bmebench-a-bme-123-ieeetmc-radarode-an-ode-embedded-d:dev`. The original grade.py is archived as repair3/frozen_grade.py. The final verifier changes only batching and acceptance limits relative to that file.')
Path('../A-REPORT.md').write_text('\n'.join(lines)+'\n')
assert len(failed(strong))>=4
assert all(min(map(margin,m.values()))>=15 for m in allm)
status=json.loads(Path('../A-STATUS.json').read_text())
status.update(status='ready_for_b',strong_baseline_failed_regimes=len(failed(strong)),wrong_controls_failed=len(controls))
Path('../A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
