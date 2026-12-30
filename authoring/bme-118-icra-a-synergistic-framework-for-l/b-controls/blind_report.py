from pathlib import Path
import datetime as dt, json, sys
base=Path(__file__).resolve().parent
author=base.parent
task=author.name
jobs=author.parents[1]/'synth/b-verify-jobs'
read=lambda p:json.loads(p.read_text())
controls=base/sys.argv[1]
def trial(mode):
    job=jobs/(task+'-'+mode)
    assert read(job/'lock.json')['harbor']['version']=='0.28.0'
    file,=job.glob('*/result.json')
    result=read(file)
    assert result['exception_info'] is None and result['reward_valid']
    times=result['verifier']
    sec=(dt.datetime.fromisoformat(times['finished_at'])-dt.datetime.fromisoformat(times['started_at'])).total_seconds()
    return read(file.parent/'verifier/results.json'),float((file.parent/'verifier/reward.txt').read_text()),sec,read(job/'result.json')['stats']['n_errored_trials']
oracle,reward,seconds,errors=trial('oracle')
nop,nreward,nseconds,nerrors=trial('nop')
strong=read(controls/'competent/results.json')
out=[]
p=out.append
p("""# Round 1 independent verification

## Public review and freeze

All 18 public SHA-256 entries matched. I found no publication or machine identifiers in the public text, C++ comments, Python sources or coefficient labels. The Dockerfile inherits the authorized arm64 physics-robotics image and keeps root. The Python hooks drive a loaded three-section Cosserat boundary solve and learned C++ servo. This is an offline CPU phantom with stateful physical feedback. I found no conflicting acceptance rules.

The Round 1 verifier was developed independently and its motion and load amplitudes were calibrated before this repair. For B1 I verified the prior freeze and changed only grade.py. Previously a byte-identical required file raised before the first simulation. Now the mandatory integration check records each unchanged filename and stays failed through pooled scoring. Missing, symlinked or nonregular required files still stop before execution. The physics, seeds, limits and worker are unchanged. B-freeze.sha256 and b-controls/frozen.sha256 contain the refreshed hashes.

## Workloads and scoring

Each of six regimes contributes two runs. Every run has 18 approach updates. Scored counts per replica are 60 slow servo, 82 high-play reversals, 74 axial wave, 90 maximum payload, 100 extended marker loss and 86 depth sweep. Pooled RMS weights each of the 984 scored ticks equally. Each physical limit is mandatory even when its regime has fewer ticks. Seeds are 319718 + 713i for zero-based run i.

The reference follows a smooth approach and rotating pulls with axial oscillation. Two spheres move on opposing normals and change shaft depth. The simulation independently solves calibration poses, applies noisy partial sensing, checks firmware output against the reported backbone, updates play and guide memory and solves at the next load. Both temperatures and doses persist across the approach boundary. Gap uses projection onto all closed segments. Approach commands count toward acceleration at the scoring boundary.

The verifier hashes the clean rig, rebuilds C++ and copies regular Python submissions into a temporary tree. A single unprivileged worker gets immutable current observations over pipes. The parent holds future data and recomputes commands and physics. The worker traces firmware and advance calls and checks shapes and finiteness. A two-CPU affinity mask, single-thread BLAS, 3 GiB address-space limit, per-frame aggregate worker RSS samples and 560 s alarm bound execution. RSS sampling can miss short subprocess peaks. Manual runs also use a 3 GiB Docker limit. No GPU is requested. Unsafe sources and worker faults report only the checks reached.

## Native Harbor 0.28.0
""")
p('| Agent | Reward | Passed | Failed | Verifier seconds | Exceptions |')
p('|---|---:|---:|---:|---:|---:|')
for name,r,v,s,e in [('oracle',oracle,reward,seconds,errors),('nop',nop,nreward,nseconds,nerrors)]:
    p(f"| {name} | {v} | {r['counts']['pass']} | {r['counts']['fail']} | {s:.6f} | {e} |")
p(f'\nThe 600 s timeout is {600/seconds:.2f} times measured oracle verification time.\n')
from math import isclose, sqrt
runs=['slow_servo','reversal','axial_wave','heavy_load','blind_arc','cross_sweep']
weights=[60,82,74,90,100,86]*2
for mode,data in [('oracle',oracle),('nop',nop)]:
    receipt=next((jobs/(task+'-'+mode)).glob('*/verifier/results.json'))
    assert (controls/mode/'results.json').read_bytes()==receipt.read_bytes()
    cases=data['cases']
    assert data['counts']['total']==14
    assert [c['name'] for c in cases]==['integration']+[f'{runs[i%6]}/{i}' for i in range(12)]+['pooled']
    for metric in ['body','tracking','speed','accel','thermal','aim']:
        expected=sqrt(sum(w*c[metric]**2 for w,c in zip(weights,cases[1:-1]))/sum(weights))
        assert isclose(expected,cases[-1][metric],rel_tol=1e-12)
    p(f"Harbor trial `{receipt.parents[1].name}` completed all 12 simulations and pooled scoring for {mode}.\n")
assert not nop['cases'][0]['pass'] and nop['cases'][0]['unchanged']==['cosserat.py','control_node.py']
assert read(controls/'standalone-bypass/results.json')==nop
p(f"Both native results.json files matched their respective network-disabled 3 GiB repeats byte for byte. I recomputed all six pooled RMS values from run lengths and run scores for both agents. The nop pooled tracking error was {nop['cases'][-1]['tracking']:.9f} mm against 0.385 mm. The oracle repeat peaked at {(controls/'oracle/log').read_text().splitlines()[-1]} bytes.\n")
p('## Wrong controls\n')
p('| Submission | Pass | Fail | Reward | Failed regimes | Peak container bytes |')
p('|---|---:|---:|---:|---|---:|')
for mode in ['nop','standalone-bypass','static','competent','winner','nan','crash','malformed']:
    sub=controls/mode
    r=read(sub/'results.json')
    v,mem=(sub/'log').read_text().splitlines()[-2:]
    failed=', '.join(k for k,vv in r['families'].items() if not vv)
    p(f"| {mode} | {r['counts']['pass']} | {r['counts']['fail']} | {v} | {failed} | {mem} |")
for mode in ['missing','symlink','fifo','estimator_only','controller_only']:
    sub=controls/mode
    r=read(sub/'results.json')
    v,mem=(sub/'log').read_text().splitlines()[-2:]
    assert float(v)==0
    failed=', '.join(k for k,vv in r['families'].items() if not vv)
    p(f"| {mode} | {r['counts']['pass']} | {r['counts']['fail']} | {v} | {failed} | {mem} |")
p("""
The standalone program compiles but leaves both hooks unchanged. The static control uses the raw encoder shape and cancels the drive. The independent competent controller fits gains and play by bounded nonlinear least squares, filters marker residuals into a lateral load estimate, models guide memory, predicts two frames of motion, heat and dose, and uses two bounded linearized solves with velocity and acceleration penalties. The winner is the archived Round 0 submission. The nan, crash and malformed controls inject invalid outputs or a worker exception.

The B1 regression checks remove a required file, replace one with a symlink or named pipe, or add a newline to just one required file. The first three stop before candidate execution. Each single-file edit reports the remaining unchanged file and reproduces all 12 nop runs and pooled metrics.

## Continuous reserve

Upper-limit reserve is 100 × (1 − observed / ceiling). Clearance uses 100 × (observed / floor − 1). Actuator ratios use the public component limits before numerical tolerance. Values are rounded for display only.
""")
p('| Metric | Limit | Oracle | Two-step | Oracle reserve |')
p('|---|---:|---:|---:|---:|')
margins=[]
def row(label,limit,fn,sign=1):
    a,b=[fn(r['cases'][1:]) for r in (oracle,strong)]
    margin=100*sign*(1-a/limit)
    margins.append(margin)
    p(f'| {label} | {limit} | {a:.9f} | {b:.9f} | {margin:.3f}% |')
for name,pooled,run in zip(['body','tracking','speed','accel','thermal','aim'],[.155,.385,.257,.049,.915,.81],[.185,.475,.300,.067,.965,1.105]):
    row(name+' pooled',pooled,lambda c:c[-1][name])
    row(name+' worst run',run,lambda c:max(x[name] for x in c[:-1]))
for name,bound in [('max_tip',1.06),('max_dose',78),('min_gap',4)]:
    row(name,bound,lambda c:(min if name=='min_gap' else max)(x[name] for x in c[:-1]),-1 if name=='min_gap' else 1)
for i,name in enumerate(['trim','increment','command']):
    row(name+' ratio',1,lambda c:max(x['actuator_ratios'][i] for x in c[:-1]))
p('\n## Reproduction\n')
p('From the benchmark root, set the shell variables below. The native script replaces the two named job directories. The private control script writes each result beneath b-controls in the selected SET directory.\n')
p(f'''\x60\x60\x60bash
id={task}
b=authoring/$id/b-controls
(cd tasks/$id/tests && sha256sum -c ../../../$b/frozen.sha256)
docker build -t bmebench-b-$id:verify tasks/$id/environment
SET=replay bash "$b/blind.sh" nop standalone-bypass static competent winner nan crash malformed oracle
SET=replay bash "$b/integration.sh"
docker rmi -f bmebench-b-$id:verify || true
bash "$b/native.sh"
\x60\x60\x60''')
p(f'\nMeasured controls are in b-controls/{controls.name}. Per-tick peak errors for the two-step controller are reproducible with the same seeds and integration sequence.\n')
for c in strong['cases'][1:-1]:
    if not c['pass']:
        p(f"- {c['name']} reached {c['max_tip']:.9f} mm peak tip error and {c['aim']:.9f} mm aiming RMS.")
winner=read(controls/"winner/results.json")
example=next(c for c in winner["cases"] if c["name"]=="axial_wave/8")
p(f"\nThe archived Round 0 winner reached {example['min_gap']:.9f} mm minimum buffered clearance in axial_wave/8 against the 4.00 mm floor. Its maximum dose reached {example['max_dose']:.9f} against 78.")
print('\n'.join(out))
print('minimum margin',min(margins),file=sys.stderr)
