from stats import *
import json
s=json.loads(Path('seed_spec.json').read_text())
runs=['dev1','dev2','fresh1','fresh2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
rows=[ln.split('|')[1].strip() for ln in Path('table').read_text().splitlines()]
axes=['Lead','Slope','Paired','Target','Energy']
metrics={n:read(n+'.log') for n in runs+controls}
head={n:margin(n+'.log') for n in runs+controls}
def line(name):
    return Path(name+'.log').read_text().splitlines()
assert all(line(n)[-2]=='1.0' and len(metrics[n])==13 for n in runs)
assert all(line(n)[-2]=='0.0' for n in controls)
assert metrics['dev1']==metrics['dev2'] and metrics['fresh1']==metrics['fresh2']
assert all(15<=v<=24 for n in runs for r in head[n] for v in r)
def fails(n,i):
    return [axis for axis,v in zip(axes,head[n][i]) if v<0]
strong=controls[-1]
multi=sum(len(fails(strong,i))>=2 for i in range(12))
assert multi>=4 and len(fails(strong,-1))>=2
seconds={n:float(line(n)[-3].split()[1]) for n in runs}
peak=max(int(line(n)[-1]) for n in runs)
assert peak<3*1024**3 and max(seconds.values())<=120
report=[]
def say(t):
    report.append(t)
def table(cols,data):
    fmt=lambda a:'| '+' | '.join(map(str,a))+' |'
    say('\n'.join([fmt(cols),fmt(['---']*len(cols))]+[fmt(r) for r in data]))
say("""# Role A validation record

**Ready for independent review.** This task couples reconstruction of intermittent multimodal telemetry with conditional generation of the target waveform. The solver must return a probabilistic signal estimate and a reproducible bank of target paths. Reward is binary. The result below establishes control separation on a reproducible test suite. It makes no claim about an unrun agent trial.

## System and source integration

The frozen inference core uses the upstream four-slot encoders, time and noise embeddings, masked transformer, residual gates, skip sum and borrowed decoder. See PROVENANCE.md for the source crosswalk and compact training adaptation. The original external patient checkpoint is unnecessary. The 409,868-byte parameter stream was fitted once on simulated pulse and ECG epochs using the authoring GPU. Verification and solving run entirely on CPU. The deployment image contains no fit procedure, patient records, external downloads or source archive.

Each route has 1,024 independent episodes of 16 beats. Each beat is one 64 Hz, 64-sample synchronized acquisition. Each suite therefore contains 196,608 beats. The phantom varies QRS morphology, arterial and optical transit, amplitude and reflected-wave timing. For restoration the original signal in a 26-sample interval is withheld. For translation the complete target lead is withheld. Per-device noise spectra, contact attenuation, shifts, pressure/optical gain, burst severity, sensor subsets and two-beat memory differ across the 12 deployments. The scoring axes cover lead intensity, slope, probe-aligned generation, actual held-out target and distributional error. The first two penalize temporal averaging that erases large slopes. The paired and energy measures penalize committing to an unsupported hypothesis. The physical target tests the resulting synthesis against the uncorrupted waveform.

The reference evaluates the colored Gaussian mixture on contact/morphology transitions, including the previous buffer under the receiving exposure. It marginalizes persistent presets, dwell age and contact modes with a scaled two-sided probability computation. Shared factors and block structure keep batches small. The modified Engine handles all modality sets and the conditional reverse path with six native level changes. The final distribution of generated waveforms is the submitted mass over the submitted candidate bank. A separate verifier replays the frozen network, with its own mask, weight loader and algebraically independent reverse-step expression. Grading uses those validated paths and the hidden clean signals. The operator therefore contributes to numerical correctness, the pressure envelope and three continuous scores. No matching of code text, arbitrary class markers or training loops is used.

## Reproduction

The final image was built with `bash check.sh build`, strictly tagged `bmebench-a-bme-173-naturemachin-versatile-cardiovascu:dev`. The linux/arm64 base ID was `sha256:8fa0b02daefc76e297edcd866801b02dc23d1f52b1651b5d57f515abac3df1b4`. Run `bash verify.sh`, `bash controls.sh`, and `bash crosscheck.sh` in the private directory. Each run uses a fresh auto-removed Docker container with networking off, 2 CPUs and 3 GiB with no extra swap. Tests and answer directories are mounted read only for this harness. The Harbor in-container entry is tests/test.sh. Direct Docker validation used the same scripts and reward file. No Harbor agent trial was run.

The 512-episode pilot revealed 13.87% worst-case slack on an independent route. Final calibration doubled the episode count. The final thresholds were rounded to five decimals from 1.238 times the full dev errors (double.log), frozen before the separate holdout. Dev seed 356291 and fresh seed 80471441 share calibrated instruments, atlas and probe bank. They independently draw presets, morphology and contact histories, burst indicators and continuous sensor noise. The only change under fresh/ is the generation seed in verify.py. This is an independent episode test on the specified deployments, not a test of new instrument families.

## Oracle results

Times come from the verifier's monotonic clock including simulation, submission subprocess, replay and scoring. Peak is the whole container cgroup memory. Metrics matched to all nine reported decimals within each repeated pair.""")
table(['Run','Reward','Inference s','Verify s','Peak MiB','600 s / verify'],[[n, line(n)[-2],line(n)[2].split()[1],seconds[n],f'{int(line(n)[-1])/2**20:.1f}',f'{600/seconds[n]:.2f}×'] for n in runs])
say('Headroom is 100 × (limit − observed) / limit. Pooled metrics are equal-weight means of the twelve route scores.')
table(['Axis','Limit','Dev','Dev %','Fresh','Fresh %'],[[a,f'{POOL[j]:.5f}',f'{metrics["dev1"][-1][j]:.9f}',f'{head["dev1"][-1][j]:.2f}',f'{metrics["fresh1"][-1][j]:.9f}',f'{head["fresh1"][-1][j]:.2f}'] for j,a in enumerate(axes)])
say('Each entry below gives dev / holdout headroom in percent. All 60 deployment limits must hold simultaneously in addition to the five pooled limits.')
table(['Route']+axes,[[rows[i]]+[f'{a:.2f} / {b:.2f}' for a,b in zip(head['dev1'][i],head['fresh1'][i])] for i in range(12)])
say('Discrete checks require zero violations. Percentage headroom does not apply to these checks.')
table(['Invariant','Dev 1 and 2','Fresh 1 and 2'],[[a,'pass','pass'] for a in ['Immutable network and weights','Shape, floating type and finite values','Simplex range and row-sum tolerance','Initial probes and all six updates within 3e-5','Observed sample lock by construction','All decoded pressure samples in [25,230] mmHg']])
say("""## Mechanical controls

The four private controls are in a-controls/. Nop leaves the installed Engine untouched. The separate CLI uses a complete implementation outside the installed engine and passes an independent schema check. Both fail at the unimplemented imported entry point. The static decoder integrates sensors, recorder preset and noise classes for each beat in isolation. The strong decoder solves the full joint maximum-probability path problem by dynamic programming with exact exposure, previous-window memory, switch hazards, gain, delay, burst mixture and persistent calibration. It uses the same correct frozen network and path implementation as the oracle. Its predictions represent one most probable complete history. This is a legitimate sequence estimator, but uncertain alternatives matter under these losses.

The independent small-instance check (crosscheck.py, crosscheck.log) exhaustively sums and maximizes complete histories for single-lead and three-lead windows. Maximum absolute probability errors were 1.56e−15 and 1.14e−14 or less, respectively. Both optimal paths agreed. The solved public smoke also passed.""")
table(['Control','Reward','Failed pooled axes','Routes failing any','Routes failing ≥2'],[[n,line(n)[-2],', '.join(fails(n,-1)) if metrics[n] else 'entry failure',sum(bool(fails(n,i)) for i in range(12)) if metrics[n] else 'not scored',sum(len(fails(n,i))>=2 for i in range(12)) if metrics[n] else 'not scored'] for n in controls])
table(['Pooled control']+axes,[[n]+[f'{x:.9f}' for x in metrics[n][-1]] for n in controls[2:]])
table(['Route','Static misses','Joint path misses'],[[rows[i]]+[', '.join(fails(n,i)) or 'none' for n in controls[2:]] for i in range(12)])
say('The strong baseline failed at least two metrics on '+str(multi)+' routes and at least one on all twelve. The status field counts routes with two or more misses. See the per-run logs for all raw values. Only synthetic signals were assessed.')
Path('A-REPORT.md').write_text('\n\n'.join(report)+'\n')
print('ready',multi,peak,seconds)
Path('A-STATUS.json').write_text(json.dumps(dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['Synchronized ECG, arterial pressure and optical pulse restoration and translation','Finite-duration contact and clock inference through correlated two-beat telemetry','Multi-scale masked transformer and auxiliary decoder reuse','Deterministic conditional diffusion with distributional waveform scoring'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi),indent=2)+'\n')
