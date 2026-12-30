import json,sys,hashlib
from stats import *
runs=['dev1','dev2','fresh1','fresh2']
controls=['r0_winner','strong_competent_baseline','two_step','decoupled_or_static','standalone_bypass','nop']
lines={n:Path('logs/'+n+'.log').read_text().splitlines() for n in runs+controls}
def records(n,key):
    return [s.split() for s in lines[n] if s.startswith(key+' ')]
def misses(n,i):
    return [k for k,x in zip(axes,margins(n)[i]) if x<0]
def count(n):
    return sum(bool(misses(n,i)) for i in range(12))
def hard(n):
    return sum('True' in r for r in records(n,'case'))
def q(n):
    return lines[n][-2]
for n in controls:
    assert q(n)=='0.0',n
    if n!='nop':
        assert len(read(n))==13 and len(records(n,'calibration'))==3,n
        assert hard(n)==(0 if n=='standalone_bypass' else 12)
        assert count(n)>0
    else: assert any('NotImplementedError' in s for s in lines[n])
for n in controls[:2]:
    assert count(n)>=4 and misses(n,-1)
for n in runs:
    assert q(n)=='1.0' and len(read(n))==13 and hard(n)==12
    assert len(records(n,'calibration'))==3
    assert all(r[2]=='True' for r in records(n,'calibration'))
for x,y in [('dev1','dev2'),('fresh1','fresh2')]:
    assert read(x)==read(y) and records(x,'calibration')==records(y,'calibration')
head=[v for n in runs for row in margins(n) for v in row]
assert 15<=min(head)<=max(head)<=24
times={n:[float(x) for x in records(n,'inference')[0][1::2]] for n in runs}
peak=max(int(lines[n][-1]) for n in runs)/2**20
factor=min(min(420/i,550/v,600/v) for i,v in times.values())
assert factor>=4 and peak<3072
report=[]
say=report.append
def table(keys,data):
    row=lambda r:'| '+' | '.join(map(str,r))+' |'
    say('\n'.join([row(keys),row(['---']*len(keys))]+[row(line) for line in data]))
say("""# Round 1 validation record

The Round 0 trajectory solved the original task by smoothing the entire sequence, with one sensor preset per episode and an independent final path bank. In this version, measurements arrive one frame at a time through a blocking pipe. Each reply is received before the next input is written. The retained preset can change at a contact exit. The old exposure keeps its original gain and delay across that exit.

The generated target also drives a separate sensor. Its four rectified projections deposit integer charge. Pulse releases consume a fixed amount, residual charge persists and contact sensitivity changes. A common burst affects the analog covariance and the reliability of pulse reports. The receiver has to preserve uncertainty about the episode probe, beat and post-release residual while issuing a distribution for the first heavy traffic frame in a five-beat horizon. It has no opportunity to revise a display or its forecast.

## Device and reference

The paper and official implementation mapping, source hashes and compact fitting details are in PROVENANCE.md. The original encoders, residual transformer and borrowed output decoder still run six noise-conserving transitions. Both the event sensor and the proper waveform score use the locked final bank. Target error compares against an independently held-out clean phantom channel. The pressure guard covers every candidate and probe after the lock. These are synthetic monitor tests with no claim of clinical performance.

Each deployment has 1,024 independent episodes of 16 beats. Together the twelve routes cover 196,608 scored beats at 64 samples per beat. They exercise optical pulse, pressure and ECG translation, interrupted target windows and mixed-channel conditioning. The phantom varies transit, amplitude, reflected waves, QRS morphology, contact loss, delay, gain, spectral interference, burst severity, and memory. Network and weight digests are checked before import. A fresh candidate process receives calibration and observation arrays only. A separate model performs replay with its own mask construction and algebraically distinct path update.

The solution carries a joint distribution over preset, contact, dwell age, morphology, probe and charge. It keeps burst-specific transmission likelihoods separate until applying the event evidence. The forecast integrates survival over all five future beats. The verifier independently computes the reference first-arrival law with a dense contact, age and morphology transition. Small stream checks use direct sums over transitions, including forced contact exit and deterministic burst probabilities, and a repeated reset. The stand-alone cross-check compares both waveform-driven observations and the full forecast table. See logs/crosscheck.log.

## Calibration

The 512-episode pilot preceded the final 1,024-episode design. A first validation passed with only 14.19% Charge headroom on PE→B. I included that run in development calibration. The two calibration seeds were 183719 and 47019263. The final limits are the two runs' mean errors divided by 0.805 for each route or 0.8225 for each pool and rounded to six decimal places. The pool limits are strictly lower than the averages of route limits. The new holdout seed 612743059 was run after freezing all limits. It redraws all episode states, burst histories, reports and noise on the same instruments. It does not test unseen instrument families.

## Measured results

The following runs installed solution/solve.sh in fresh Docker containers. Repeated scores and calibration diagnostics matched exactly at printed full precision for both seeds. The timing columns include inference and verifier wall time. Peak memory is the whole cgroup.""")
table(['Run','Reward','Inference s','Verifier s','Peak MiB','420 / inference','600 / verifier'],[
    [n,q(n),f'{i:.3f}',f'{v:.3f}',f'{int(lines[n][-1])/2**20:.2f}',f'{420/i:.2f}×',f'{600/v:.2f}×'] for n,(i,v) in times.items()])
err=max(float(r[-3]) for n in runs for r in records(n,'case'))
cal=max(float(r[4]) for n in runs for r in records(n,'calibration'))
say(f'Maximum path replay difference was {err:.3g}. The largest absolute small-stream probability difference was {cal:.3g}. All pressure, hook, reset, shape and probability checks passed. The minimum measured time margin including the 550 second watchdog was {factor:.2f}×.')
table(['Pooled axis','Cap','Dev','Fresh'],[[k,f'{c:.6f}',f'{d:.9f}',f'{f:.9f}'] for k,c,d,f in zip(axes,caps[-1],read('dev1')[-1],read('fresh1')[-1])])
say(f'Headroom is 100 × (1 − score / limit). All 78 ceilings are mandatory. The observed range was {min(head):.2f}% to {max(head):.2f}%. Each cell below gives dev / holdout percentages.')
table(['Route']+axes,[[route]+[f'{x:.2f} / {y:.2f}' for x,y in zip(a,b)] for route,a,b in zip(routes,margins('dev1'),margins('fresh1'))])
say("""## Control evidence

All controls use the same frozen limits, verifier and dev streams. The archived engine and telemetry modules were reconstructed from tracked trajectory patches 10, 11 and 15 on the archived starter. The patch files and recovery digests are in a-controls/r0_winner. The adapter invokes the original generator and the unmodified infer_mass on every available prefix, taking the final beat. It grants the full new conditional law of probe and charge given morphology and grants the complete oracle forecast. It preserves the old morphology marginal. Thus even the upgraded wrapper fails for numerical reasons on scored deployments. It never receives future observations.

The strong baseline runs the joint two-link update and full forecast. Between frames it approximates the state by the product of the front-end marginal and the joint probe-charge marginal. The two-step control retains the full current filter and extrapolates the second conditional hazard geometrically for the last three frames. The decoupled control propagates the charge distribution but uses sampled-link evidence alone. The bypass fills gaps by interpolation or estimates an absent target by the mean input waveform, constructs a probe path and runs the same receiver. Nop uses the untouched starter.""")
table(['Control','Reward','Routes missing ≥1','Routes missing ≥2','Pooled misses','Route hard passes'],[
    [n,q(n),count(n),sum(len(misses(n,i))>=2 for i in range(12)),', '.join(misses(n,-1)) or 'none',hard(n)] for n in controls[:-1]]+[['nop',q('nop'),'unimplemented','—','—','—']])
table(['Control']+axes,[[n]+[f'{v:.8f}' for v in read(n)[-1]] for n in controls[:-1]])
table(['Route','Winner misses','Strong misses','Two-step misses'],[[r]+[', '.join(misses(n,i)) or 'none' for n in controls[:3]] for i,r in enumerate(routes[:-1])])
say("""## Reproduction and scope

From this private directory run `bash check.sh build`, `bash check.sh oracle check`, `bash verify.sh dev1 dev2 fresh1 fresh2` and `bash controls.sh r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop two_step`. Run `python3 -B audit.py` and `python3 -B report.py` to verify digests, threshold agreement and the recorded control matrix. The strict build tag is `bmebench-a-bme-173-naturemachin-versatile-cardiovascu:r1`. Remove it after verification. All runs use the ARM64 CPU base, no networking, two CPUs, the four specified thread environment settings and 3 GiB with no extra swap. The inner verifier sets single-threaded numerical libraries.

This record covers the development verifier in Docker. Role B owns independent grader design and native Harbor validation. No fresh solver success rate is inferred from these controls.""")
Path('A-REPORT.md').write_text('\n\n'.join(report)+'\n')
s=json.loads(Path('seed_spec.json').read_text())
status=dict(status='ready_for_b',round=1,task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,
    repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['Four-slot conditional synthesis and restoration',
    'Causal contact-age and switched preset estimation','Charge-conserving event telemetry with shared burst corruption',
    'Five-beat first-arrival forecast'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=count(controls[1]),
    r0_winner_failed_regimes=count(controls[0]),control_rewards={n:float(q(n)) for n in controls},
    oracle_rewards={n:float(q(n)) for n in runs},continuous_caps=78,headroom_percent=[min(head),max(head)],
    min_runtime_factor=factor,peak_mib=peak,holdout_seed=612743059)
if '--ready' in sys.argv:
    Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status,indent=2))
