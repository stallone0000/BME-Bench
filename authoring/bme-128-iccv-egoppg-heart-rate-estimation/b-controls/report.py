import json,datetime,pathlib
P=pathlib.Path
b=P('b-controls')
def load(p): return json.loads(p.read_text())
def result(key): return load(b/(key+'.json'))
o,s,ab=map(result,['oracle','strong','optical-only'])
print("""# Role B independent verification, round 0

**Needs Role A repair.** The strong classical control wins on the frozen independent workload. The reference implementation fails rest Motion. These findings apply to this generator. The contract withholds the nuisance distribution, so they do not establish performance on the previous generator.

## Scope and independence

The eight public digests matched the handoff. No identifying provenance or local paths found in public contents. The arm64 neuro-signal base inherits root. The contract specifies the sign, timing, normalization, lag scan, percentile and inclusive thresholds. There is no malformed-input API or causal restriction. The original tests were moved unread to b-controls/original-tests. The replacement tests were hashed before invoking the oracle or reading its implementation. Round 0 has no archived winner requirement.

## Tests

The grader synthesizes 48 one-minute 12-bit captures and calls the hash-checked sensor.acquire for each, including the PyTorch spatial gate and optical/inertial attention. It runs forward and track in separate unprivileged processes using fresh copies of only the three allowed modules. The trusted process runs sensor.integrate and computes all reference metrics. The worker protocol checks floating arrays, dimensions, terminal zero, finiteness and rate bounds. Failures in the pipeline stop scoring. Two additional rest replays check both frequencies for exact output stability. Replays have no weight in the means.

Each regime has two 10 Hz and two 30 Hz captures. Rest, slow pulse, high effort, ascending ramp, cadence crossing, vigorous gait, mount slip, illumination flicker, frequent blinks, increased sensor noise, recovery and saturating glare each contribute 1/12 of the pooled mean. The profile named dim increases noise at fixed nominal brightness. Delayed motion, time-varying coupling, quadratic distortion, optical timing differences, gaze and respiration vary within captures. The 116 checks comprise 48 valid captures, 65 ceilings, two replays and pipeline completion. Every check is mandatory. The 540 s guard and 20 ms cgroup anonymous plus shared memory sampling enforce resource limits on CPU. Sampling can miss brief peaks and excludes file cache. The process split is not a hardened sandbox against malicious native code.

## Outcomes

|Run|Pass|Fail|Total|Reward|Guard seconds|Sampled peak bytes|
|---|---:|---:|---:|---:|---:|---:|""")
for k in ['oracle','nop','standalone-bypass','static','strong','optical-only']:
 r=result(k)
 c=r['counts']
 reward='0.0' if c['fail'] else '1.0'
 if (b/(k+'.reward')).exists(): assert (b/(k+'.reward')).read_text().strip()==reward
 print(f"|{k}|{c['pass']}|{c['fail']}|{c['total']}|{reward}|{r['seconds']:.4f}|{r['peak_bytes']}|")
print("""
The untouched starter fails the module boundary immediately. The standalone bypass synthesizes a 75 bpm signal without using the measurements. Static uses the spatial mean of weighted differences and a single periodogram maximum. Strong reverses the acquisition gains, restores intensity, normalizes against trim, selects bright and stable tissue, uses iterative robust spatial weighting and recovers four-second phase advances by local complex demodulation. It needs no explicit IMU regression. Only three of four required controls failed. Optical-only is an extra oracle ablation.

## Native Harbor 0.28.0

|Agent|Reward file|Exceptions|Verifier seconds|Trial seconds|600 s / verify|
|---|---:|---:|---:|---:|---:|""")
def duration(d):
 return (datetime.datetime.fromisoformat(d['finished_at'].replace('Z','+00:00'))-datetime.datetime.fromisoformat(d['started_at'].replace('Z','+00:00'))).total_seconds()
for k in ['oracle','nop']:
 trial=next((P('../../synth/b-verify-jobs')/(P.cwd().name+'-'+k)).glob('*/result.json'))
 r=load(trial)
 v=duration(r['verifier'])
 reward=(trial.parent/'verifier/reward.txt').read_text().strip()
 assert r['exception_info'] is None and float(reward)==r['verifier_result']['rewards']['reward']
 print(f"|{k}|{reward}|0|{v:.6f}|{duration(r):.6f}|{600/v:.2f}×|")
print("""
## Reproduction and repair

Run these commands from the task's authoring directory. The native script replaces only the two specified Harbor job directories.

```bash
id=bme-128-iccv-egoppg-heart-rate-estimation
task=../../tasks/$id
(cd "$task/tests" && sha256sum -c "../../../authoring/$id/b-controls/frozen.sha256")
bash b-controls/native.sh
docker build -t bmebench-b-$id:verify "$task/environment"
for c in strong standalone-bypass static optical-only; do
  bash b-controls/run.sh "$c"
done
docker rmi -f bmebench-b-$id:verify || true
```

Use capture('rest', 3) with seed vector [842917, 0, 3] at 10 Hz. Per-capture Motion values are diagnostic. The ceiling applies to the four-record mean.

|Rest capture|Oracle Motion|Strong Motion|Optical-only Motion|
|---|---:|---:|---:|""")
for i in range(4):
 print('|'+str(i)+'|'+'|'.join(str(r['cases'][i]['metrics'][2]) for r in [o,s,ab])+'|')
print(f"""
Replacing the oracle regression call with residual = y changes rest Motion from {o['families']['rest']['Motion']} to {ab['families']['rest']['Motion']}, but gait Motion rises from {o['families']['gait']['Motion']} to {ab['families']['gait']['Motion']}. Investigate whether fitting acceleration to weakly contaminated pulse removes genuine pulse energy. Validate a correction gated by independent optical evidence of motion on both cases. The 15% headroom target for regime Motion is at most 0.03961.

The independent generator uses mostly opposite spatial motion gradients. Spatial averaging can suppress these while preserving the shared pulse. To make the distinction reproducible, specify a plausible range of coherent skin motion relative to pulse amplitude and how it differs from trim illumination. Include same-direction motion across both eyes, varying delays and spatial gradients in the calibration set. Revalidate on fresh seeds with the strong control and the oracle. Tightening the rest Motion ceiling alone would penalize the oracle first. Keep the frozen counterexample for regression testing.

## All mandatory accuracy comparisons

Headroom is 100 × (1 − oracle / ceiling). The unrounded JSON values determine acceptance. Only rest Motion misses 15%.

|Regime|Metric|Oracle|Strong|Ceiling|Oracle headroom|
|---|---|---:|---:|---:|---:|""")
for c in o['cases']:
 if 'limit' in c:
  n,m=c['name'].split('/')
  x,y=c['value'],c['limit']
  print(f"|{n}|{m}|{x}|{s['families'][n][m]}|{y}|{100*(1-x/y):.3f}%|")
