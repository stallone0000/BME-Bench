import json
from pathlib import Path
from datetime import datetime
a=Path(__file__).resolve().parents[1]
jobs=a.parents[1]/'synth/b-verify-jobs'
data={}
times={}
lines=[]
say=lines.append
say("""# Independent fMRI recovery review

## Scope and freeze

All nine public SHA-256 values matched PUBLIC-HANDOFF.md. I found no paper, repository or machine identifiers in those files. The authorized neuro-signal ARM64 base inherits root. This CPU inverse problem uses the vendored component partition, roll, rotary and patch convolution operators, nonlinear temporal and spatial scans, and scanner normalization. No clinical outcome is inferred.

I moved the existing tests aside unread and wrote the generator, worker and scoring program before inspecting the solution. The first launch exposed a component/sample axis error in my direct Pearson calculation. The sole correction after the initial freeze transposes those axes before flattening. See b-freeze-v2.sha256 for the evaluated files. The erroneous launch is excluded. The limits, seeds and workloads were unchanged.

## Method

Each run samples Gaussian traces with the calibrated time kernel, changing shared coupling and component loadings. Direct sample Pearson matrices supply both truths. A private frozen encoder computes the corrupted oriented archive and the noiseless canonical targets. The twelve rows in regimes.py cover the two motion boundaries, varying leakage, acquisition gaps, rapid oscillations, background covariance, sparse fine readings, regular row loss, a two-window dip, high noise, a 36-sample archive and sign-changing coupling. Each has equal weight.

Each record goes to a fresh CPU interpreter with one numerical thread. The verifier authenticates locked files and prefixes, checks both entry points, unchanged inputs, tensor representation and finiteness, then reads fixed-size numerical output. Independent scatter pooling, spectral tests, diagonal, symmetry, magnitude and power checks gate each run. The six errors use the public definitions including unscaled pooling. All 91 checks are mandatory. A 570 s guard defaults to zero on failure. Memory is sampled at 50 ms intervals. Manual controls also use a 3 GiB cgroup. The public contract allows custom inverse methods. The private encoder runs in acquisition and scoring regardless of the candidate's implementation. Shared root and sampled memory checks cannot guarantee containment of malicious code or detection of brief peaks. Malformed outputs and source tampering are tested separately. The contract specifies only valid records and permits future samples.

## Native Harbor 0.28.0

| Agent | Reward | Verification seconds | Exceptions | Peak sampled bytes | Trial |
|---|---:|---:|---:|---:|---|""")
def load(path):
    return json.loads(path.read_text())
for name in ['oracle','nop']:
    job=jobs/(a.name+'-'+name)
    trial,=job.glob('*/result.json')
    v=load(trial)['verifier']
    stamp=lambda k:datetime.fromisoformat(v[k].replace('Z','+00:00'))
    times[name]=(stamp('finished_at')-stamp('started_at')).total_seconds()
    path=trial.parent/'verifier'
    data[name]=load(path/'results.json')
    reward=(path/'reward.txt').read_text().strip()
    exceptions=load(job/'result.json')['stats']['n_errored_trials']
    assert not exceptions and data[name]['counts']['total']==91
    say(f"| {name} | {reward} | {times[name]} | {exceptions} | {data[name]['peak_bytes']} | {trial.parent.name} |")
for name in ['standalone','static','strong','round-1','round-0','nonfinite','tamper']:
    path=a/'b-final-runs'/name
    data[name]=load(path/'results.json')
    assert data[name]['counts']['total']==(1 if name=='tamper' else 91)
    assert float((path/'reward.txt').read_text())==float(data[name]['counts']['fail']==0)
say(f"""
The configured 600 seconds gives {600/times['oracle']:.3f}× the observed oracle duration. Four times that duration is {4*times['oracle']:.6f} seconds. The host was shared with concurrent jobs.

## Discrimination

| Method | Reward | Passed | Failed | Physical passes | Failed quantitative families |
|---|---:|---:|---:|---:|---|""")
for name,d in data.items():
    c=d['counts']
    failed=[k for k,v in d['families'].items() if k not in ('source','physical') and v['fail']]
    say(f"| {name} | {float(not c['fail'])} | {c['pass']} | {c['fail']} | {d['families'].get('physical',{}).get('pass',0)} | {', '.join(failed) or 'none'} |")
say("""
The private controls were retained from the earlier independent review. Standalone computes local NumPy correlations without the instrument. Static uses pilot offsets and constant power. Strong conditions a Gaussian process on means and pilots, searches 128 orientations at six powers through both stages, corrects interference and flips signs, then fits QR contrasts and power in two bounded L-BFGS-B stages of 200 and 350 iterations. Round-1 uses the archived half-power initialization. Round-0 omits polarity recovery. Nop leaves the starter untouched. Nonfinite injects NaNs. Tamper changes rotary.py and fails before any workloads. Unavailable scores count as failures.

## Numerical evidence

Margin is 100 × (1 − oracle / ceiling). A margin under 15% misses the requested calibration. Errors and ceilings use round-trip float precision.

| Run | Axis | Oracle | Strong | Ceiling | Margin % |
|---|---|---:|---:|---:|---:|""")
def scores(name):
    return {(c['name'],c['family']):c for c in data[name]['cases'] if 'value' in c}
o,s=scores('oracle'),scores('strong')
assert len(o)==len(s)==78
margins={}
for key,c in o.items():
    val,lim=c['value'],c['limit']
    margin=100*(1-val/lim)
    margins[key]=margin
    say(f"| {key[0]} | {key[1]} | {val} | {s[key]['value']} | {lim} | {margin:.6f} |")
defects=[]
if data['oracle']['counts']['fail']:
    defects.append(f"Oracle failed {data['oracle']['counts']['fail']} checks.")
if min(margins.values())<15:
    k=min(margins,key=margins.get)
    defects.append(f"{sum(m<15 for m in margins.values())}/78 oracle margins below 15%. Worst is {k[0]} {k[1]} at {margins[k]:.6f}%, oracle {o[k]['value']}, strong {s[k]['value']}, ceiling {o[k]['limit']}.")
if times['oracle']>150:
    defects.append(f"Harbor oracle verification took {times['oracle']} s. The 600 s timeout falls short of 4× ({4*times['oracle']:.6f} s).")
for name in ['strong','round-1','round-0','standalone','static','nop']:
    if not data[name]['counts']['fail']:
        defects.append(f"The {name} control scored 1.0 on all 91 checks, including all 78 numerical limits.")
if data['strong']['counts']['fail'] and len({key[1] for key,c in s.items() if not c['passed']})<2 and len({key[0] for key,c in s.items() if not c['passed'] and key[0]!='pooled'})<2:
    defects.append('Strong failed fewer than two quantitative families and fewer than two individual regimes.')
say('\n## Findings and replay\n')
for defect in defects:
    say('- '+defect)
if data['strong']['counts']['fail']: say('\nStrong misses by run and axis include '+(', '.join(' '.join(k) for k,v in s.items() if not v['passed']) or 'none')+'.')
worst=min(margins,key=margins.get)
say(f"\nThe smallest oracle margin is {margins[worst]:.6f}% on {worst[0]} {worst[1]}.")
if not data['strong']['counts']['fail']:
    say("\nThe full strong replay is the counterexample. It preserves all physical constraints and meets every ceiling. The following lower bounds on ceilings retain 15% margin on this draw alone. The local calculation divides by F where applicable before taking maxima.")
    say("\n| Axis | Local minimum ceiling | Strong local maximum after scaling | Pooled minimum ceiling | Strong pooled |")
    say("|---|---:|---:|---:|---:|")
    for axis in ['Short','Archive','Change','System','Missing','Motion']:
        def largest(rows):
            return max(v['value']/(1.25 if run=='long' and axis in ('Short','Change','System') else 1) for (run,k),v in rows.items() if k==axis and run!='pooled')
        say(f"| {axis} | {largest(o)/.85} | {largest(s)} | {o['pooled',axis]['value']/.85} | {s['pooled',axis]['value']} |")
    say("\nFor repair, test higher leakage combined with larger gaps and sparse observations across multiple independent draws. Improve the inverse where the baseline and oracle overlap before setting common limits. Preserve the public envelope and verify both methods again on fresh seeds. The current suite has substantial headroom even with the simpler solver.")
if times['oracle']>150:
    say("\nRepeat the timing on an idle host to quantify contention. If the duration persists, reduce verification overhead or align the public timeout, guard and task configuration with the measured fourfold budget.")
say(f"""
From the repository root, replay all twelve seeds in tests/regimes.py with the commands below. The table identifies every individual and pooled counterexample. Retain all twelve runs for pooled comparisons.

```bash
id={a.name}
bash authoring/$id/b-controls/native-v2.sh oracle nop
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash authoring/$id/b-controls/replay.sh standalone static strong round-1 round-0 nonfinite tamper
docker rmi -f bmebench-b-$id:verify || true
```
""")
(a/'B-REPORT.md').write_text('\n'.join(lines))
print(defects)
status=dict(status='needs_a_repair',defects=defects) if defects else dict(status='ready_for_c',task_id=a.name,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,oracle_verify_sec=times['oracle'],total_hidden_cases=91,wrong_controls_failed=4,independent_oracle_verified=True)
(a/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
