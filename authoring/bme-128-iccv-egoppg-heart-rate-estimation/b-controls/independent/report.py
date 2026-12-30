from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent.parent
task=a.name
jobs=Path('synth/b-verify-jobs')
def load(p):
    return json.loads(p.read_text())
times={}
runs={}
for k in ('oracle','nop'):
    job=jobs/(task+'-'+k)
    stats=load(job/'result.json')['stats']
    assert stats['n_completed_trials']==1 and not stats['n_errored_trials']
    trial=next(job.glob('*/result.json'))
    result=load(trial)
    assert result['exception_info'] is None and result['reward_valid']
    v=result['verifier']
    times[k]=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    logs=trial.parent/'verifier'
    assert float((logs/'reward.txt').read_text())==float(k=='oracle')
    for ext,file in [('json','results.json'),('reward','reward.txt')]:
        (b/(k+'.'+ext)).write_bytes((logs/file).read_bytes())
for k in ('oracle','nop','bypass','static','strong','archived','sparse','crash','invalid'):
    d=load(b/(k+'.json'))
    assert float((b/(k+'.reward')).read_text())==float(k=='oracle')
    assert d['counts']['fail']>0 if k!='oracle' else d['counts']==dict(total=167,fail=0,**{'pass':167})
    runs[k]=d
o=runs['oracle']
assert times['oracle']<=150
assert o['families']==load(b/'pilot-7.json')['families']
assert all(c['value']<=.85*c['limit'] for c in o['cases'] if 'limit' in c)
for k in ['strong','sparse','archived']:
    assert len({c['name'].split('/')[0] for c in runs[k]['cases'] if not c['pass'] and 'limit' in c})>=2
lines=[]
def write(s): lines.append(s)
write("""# Independent verification after repair

The public handoff matched all eight SHA-256 digests. No identifying paper, repository, account, host, mirror or internal path appeared in the public files. The authorized neuro-signal arm64 image inherits root. The task is offline CPU signal reconstruction. Its timing, sign, report windows, normalization, motion scan and inclusive limits are specified. Full-record processing is allowed. The contract defines valid inputs only, so malformed data checks target submissions and returned arrays.

## Independence and physical path

I moved the existing tests unread to b-controls/independent/previous-tests. The complete initial suite and hashes in initial/ predate solution inspection. After that freeze I checked the source mapping against the upstream spatial modules and attention forward path. The final suite adds stdout enforcement and calibrates only the noise scale of the renderer. Seeds, captures, formulas and public thresholds stayed fixed. The initial low-noise run left over 39% margin everywhere. In private stress pilots, 10 and 12 counts RMS at nominal 2000 counts with 14 and 16 for vibration caused 1 and 6 ceiling failures respectively. The 6.5 and 7 count pilots with 12 for vibration cleared the 15% reserve. The final suite uses 7 and 12. These are simulation choices, not measured device specifications. The final native oracle reproduced all 65 pilot means exactly.

The parent checks the sensor digest and both changed regular files, regenerates each capture, runs sensor.acquire, and integrates the submitted increments with sensor.integrate. No cached predictions enter scoring. A crossing probe recorded one call each to ChannelPool, Conv2d, SpatialAttentionGate and MultiheadAttention. Undoing the gains recovered the standardized raw differences. Feeding negative latent pulse increments through the integrator yielded Wave 1.10e-8 and exact reference rates gave zero Rate and Change. See probe.py and probe.log.

Each regime contains four 10 Hz and four 30 Hz captures. The renderer combines varying exposure, a stationary trim, spatial shading, pulsatile tissue, eye motion, blinks, localized reflections, noisy acceleration and delayed skin movement before quantization. The 12 regimes emphasize rest, low rate, sustained effort, cadence crossing, long delay, camera tilt, glare, frequent blinks, illumination flicker, quadratic coupling, changing coupling and broadband vibration. There are three submission checks, 96 capture validity checks, two zero-weight exact replays at different rates, 65 accuracy ceilings and one memory check. Early failures report only attempted checks.

The two stages use separate unprivileged processes with a binary array protocol. The verifier checks type, shape, finite values, terminal zero, nondegenerate BVP, clinical rate bounds and repeatability. A 540 s guard leaves a default zero on timeout. The memory monitor samples cgroup anonymous and shared memory every 50 ms against 3 GiB. It excludes file cache and can miss shorter peaks. The process separation does not guarantee isolation against hostile native code.

## Native Harbor 0.28.0 and controls
""")
write(f"Both Docker jobs completed with zero exceptions. Native verification took {times['oracle']:.6f} s for oracle and {times['nop']:.6f} s for nop. The 600 s budget gives {600/times['oracle']:.2f}× the oracle time. The table uses internal grader seconds.\n")
write('|Run|Pass|Fail|Attempted|Reward|Seconds|Peak bytes|\n|---|---:|---:|---:|---:|---:|---:|')
for k,d in runs.items():
    c=d['counts']
    write(f"|{k}|{c['pass']}|{c['fail']}|{c['total']}|{float(k=='oracle')}|{d['seconds']:.4f}|{d['peak_bytes']}|")
write("""
The four mandatory controls are the unchanged starter, a standalone 75 bpm synthesizer, a median optical trace with one global periodogram estimate, and a robust classical estimator. The strong estimator reconstructs intensities, divides out trim exposure, rejects unstable pixels, iterates Huber spatial pooling, fits delayed quadratic and time-varying inertial regression above the pulse band, then demodulates local Hilbert phase. The sparse variant selects a common mechanical delay by high-frequency coherence. The extra sparse control misses only Motion, in effort and pooled. Its errors are 0.031063665100088848 against 0.025 and 0.01774639979056173 against 0.01615. The archived row replays the exact round-0 winning optical and phase modules. Crash exits with code 17 and invalid returns NaNs.

## Oracle margins

Margin is 100 times one minus error divided by ceiling. The largest regime mean gives the smallest local margin for each axis. All comparisons use unrounded values.

|Axis|Pooled|Limit|Margin|Worst regime|Error|Limit|Margin|
|---|---:|---:|---:|---|---:|---:|---:|""")
for metric in o['families']['pooled']:
    rows=[c for c in o['cases'] if c['name'].endswith('/'+metric)]
    p=rows[-1]
    w=max(rows[:-1],key=lambda c:c['value'])
    def fmt(c):return f"{c['value']:.10f}|{c['limit']}|{100*(1-c['value']/c['limit']):.3f}%"
    write(f"|{metric}|{fmt(p)}|{w['name'].split('/')[0]}|{fmt(w)}|")
write("""
## Reproducible comparison

The final verifier manifest, control modules, raw JSON and rewards are in b-controls/independent. From the benchmark root, build the environment with the prescribed verify tag, then run final-run.sh with bash and run.sh sparse with bash in that directory using root-relative script paths. The native jobs are in synth/b-verify-jobs with the task ID and oracle or nop suffix. Each row below uses the same eight seeds per regime, or all 96 for pooled.

|Regime and axis|Oracle|Strong|Sparse|Archived|Ceiling|
|---|---:|---:|---:|---:|---:|""")
for c in o['cases']:
    if 'limit' not in c:continue
    name,metric=c['name'].split('/')
    write('|'+c['name']+'|'+'|'.join(str(runs[k]['families'][name][metric]) for k in ('oracle','strong','sparse','archived'))+'|'+str(c['limit'])+'|')
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=task,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,oracle_verify_sec=times['oracle'],total_hidden_cases=167,wrong_controls_failed=4,independent_oracle_verified=True),indent=2)+'\n')
