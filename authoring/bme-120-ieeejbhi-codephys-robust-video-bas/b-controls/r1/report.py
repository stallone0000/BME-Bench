import json
from datetime import datetime
from pathlib import Path
b=Path(__file__).resolve().parent
a=b.parents[1]
id=a.name
read=lambda p:json.loads(p.read_text())
summary=[]
data={}
for agent,reward in [('oracle',1.),('nop',0.)]:
    trial,=(Path('synth/b-verify-jobs')/(id+'-'+agent)).glob('*/result.json')
    result=read(trial)
    v=trial.parent/'verifier'
    assert result['exception_info'] is None and result['reward_valid']
    assert float((v/'reward.txt').read_text())==reward==result['verifier_result']['rewards']['reward']
    stamp=lambda key:datetime.fromisoformat(result['verifier'][key].replace('Z','+00:00'))
    duration=(stamp('finished_at')-stamp('started_at')).total_seconds()
    data[agent]=d=read(v/'results.json')
    if agent=='oracle':
        seconds=duration
        assert seconds*4<=600 and d['counts']['fail']==0
    summary.append(f"| {agent} | {trial.parent.name} | {reward} | {duration:.6f} | {d['cases'][1]['value']:.6f} | {d['cases'][2]['value']} | 0 |")
rows=[]
for name,desc in [('nop','Untouched starter'),('bypass','Compiled replacement bench.py rejected by SHA-256'),('static','Reference-subtracted green with fixed B, L and R'),('strong','Iterative optical and pressure fit with codec search'),('winner','Archived Round 0 winner violated map bounds'),('malformed','NaN logits rejected on block zero'),('crash','Exception on block zero')]:
    x=read(b/(name+'.json'))
    c=x['counts']
    assert c['fail']>0
    rows.append(f"| {name} | {desc} | {c['pass']} | {c['fail']} | {c['total']} | 0.0 |")
    if name=='strong': strong=x
metrics=[]
for o,s in zip(data['oracle']['cases'][4:],strong['cases'][4:],strict=True):
    assert (o['family'],o['name'])==(s['family'],s['name'])
    margin=100*(1-o['value']/o['limit'])
    assert margin>=15
    metrics.append(f"| {o['family']} | {o['name']} | {o['value']:.10f} | {s['value']:.10f} | {o['limit']} | {margin:.3f}% | {'pass' if s['pass'] else 'fail'} |")
assert len(metrics)==42
report="""# Round 1 independent verification

**Ready for C.** The oracle passed all 46 mandatory checks. The strong control missed 13 ceilings, including pooled rate and code error. All six regimes discriminated. The smallest oracle margin was 18.055% on pooled waveform. All 42 oracle metric values matched exactly before and after disabling networking.

## Independence and system boundary

I checked the nine public hashes and reviewed source, metadata, Dockerfile and calibration for provenance. No identifying material was found. The authorized arm64 neuro-signal base inherits root. The only public configuration change was to disable networking explicitly after observing Harbor's public default. I refreshed the handoff digest and repeated both jobs. The verifier itself was frozen before reading the solution. The prior tests were moved unread to b-controls/preexisting-unread. The freeze manifest is b-controls/freeze.sha256.

After freezing I compared upstream forward methods. EmbedLayer, Encoder and Decoder match by Python AST. WeightMapGenerator uses equivalent flattening and omits a redundant squeeze on a dimension of size eight. The benchmark uses the calibrated one-plane gate and hard vector quantizer. The independent parent imports clean copies, recomputes the gain exactly, runs the codec on both submitted and clean drives, and replays the full pressure field. This verifies the mandatory readout path while allowing arbitrary legal estimators in the submission regions.

## Hidden workload

Each family has six independent runs. Each run commits three 300-frame blocks through fixed-size pipes. The unprivileged isolated Python worker gets only the current measurements. New spatial objects reset between runs. The root parent retains truth, checks protected bytes and samples aggregate RSS every 50 ms. The worker budget is 500 seconds with a 580-second outer timeout. Failures default to zero. Checks stop early on invalid inputs or execution errors. The physical model uses updated q before each sample, continuous pressure across blocks, reset camera and drive filters, and all missing times in scoring. Edge flux is checked for conservation before noise.

The seeded generator uses NumPy streams [387115, family index, run index]. It combines frequency drift, asymmetry, modulation, quadratic illumination, local drift, chromatic cross-talk, partial occlusions, quantization and bursts of loss. The sampled initial frequency range is 1.42–1.78 Hz. These engineering phantoms cover a subset of the permitted band and make no clinical claims.

| Family | Distinguishing stress |
|---|---|
| chromatic | Increased reflected-color oscillation with site-dependent leakage |
| persistence | Simultaneously increased varying camera lag and pulse retention |
| footprint | Conservative time-varying mixing up to 0.098 per edge |
| frame_loss | Five four-frame gaps with uninterrupted physical state |
| reflections | Ten nine-frame adjacent-site color mixtures |
| refill | Wider refill distribution and three irregular reloads |

All 108 blocks contribute equally to pooled means. Regime values weight the mean twice and the worst run or epoch mean once, independently per axis. Every check is mandatory. Error limits are compared before rounding. Headroom is 100 × (1 − error / limit).

## Native Harbor 0.28.0 on Docker

| Agent | Trial | Reward | Verify s | Worker interval s | Peak aggregate RSS bytes | Exceptions |
|---|---|---:|---:|---:|---:|---:|
"""+'\n'.join(summary)+f"""

The 600-second verifier allocation is {600/seconds:.2f} times oracle verification time. Raw trial logs are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. Earlier job directories were moved aside before each run.

## Discrimination and fault injection

| Control | Method or rejection | Passed | Failed | Evaluated | Reward |
|---|---|---:|---:|---:|---:|
"""+'\n'.join(rows)+"""

The independent strong implementation in b-controls/r1/strong/classical.py inverts the grid Laplacian footprint and camera lag, separates optical density directions, alternates robust spatial regression with tile drift, color and pressure fits, interpolates gaps, inverts pulse retention and scores 128 candidate inputs through the fixed codec. Its local rate surrogate uses a 2048-point spectrum with peak interpolation. The archived strategy was copied from a-controls/r0_winner. Fault injection and the archive are additional to the four required controls.

## Quantitative comparison

| Family | Metric | Oracle | Strong | Ceiling | Oracle headroom | Strong result |
|---|---|---:|---:|---:|---:|---|
"""+'\n'.join(metrics)+"""

## Reproduction from repository root

```bash
id="""+id+"""
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash authoring/$id/b-controls/r1/run.sh nop bypass static strong winner malformed crash
docker rmi -f bmebench-b-$id:verify || true
source /data/shared/envs/harbor-bench/bin/activate
for agent in oracle nop; do
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$PWD/synth/b-verify-jobs" --job-name "$id-$agent-recheck-$(date +%s)"
done
```
"""
(a/'B-REPORT.md').write_text(report)
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=id,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=seconds,total_hidden_cases=data['oracle']['counts']['total'],wrong_controls_failed=4,independent_oracle_verified=True),indent=2)+'\n')
