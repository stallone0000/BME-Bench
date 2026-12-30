from pathlib import Path
import datetime,json
b=Path(__file__).resolve().parent
a=b.parent
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):return json.loads(p.read_text())
def native(name):
    root=jobs/(task+'-'+name)
    trial=next(root.glob('*/result.json'))
    info=read(trial)
    assert info['exception_info'] is None
    times=info['verifier']
    sec=(datetime.datetime.fromisoformat(times['finished_at'].replace('Z','+00:00'))-datetime.datetime.fromisoformat(times['started_at'].replace('Z','+00:00'))).total_seconds()
    data=read(trial.parent/'verifier/results.json')
    reward=(trial.parent/'verifier/reward.txt').read_text().strip()
    print(f"| {name} | {reward} | {data['counts']['pass']} / {data['counts']['fail']} | 0 | {sec} | {data['seconds']} | {data['peak_kib']} |")
    return data
print("""# Independent verification requires repair

The public thresholds admit a classical tracker on the independent suite. It passed twice with identical family metrics and per-volume statistics. The prior measured-center strategy passed too. This finding applies to the frozen workload below. It does not establish that every generator allowed by the contract is equally easy.

## Public review and isolation

All nine SHA-256 hashes matched PUBLIC-HANDOFF.md. The public files have generic corporate notices and Apache licensing. I found no paper or repository identifier, personal account, host, internal path or mirror. The Dockerfile inherits root from the authorized ARM64 imaging base. The explicit CPU contract and zero GPU reservation govern this task. No material scoring ambiguity surfaced.

I moved the preexisting tests to b-controls/prior-unread without reading them. I froze the new files in b-controls/freeze.sha256 before accessing private implementations. Harbor runs /tests/test.sh inside the main container. The fresh Python worker loads just the three submitted sources with checked protected bytes, invokes the fixed masked-attention decoder and autoregressive loop, checks callback counts and input mutation and writes new arrays in temporary storage. Truth stays in the grading process. The checks address ordinary submission bypasses. Python in a shared root container cannot guarantee isolation against hostile introspection or arbitrary native code. The 3 GiB check monitors worker high-water RSS. Manual replays also use a 3 GiB container limit.

Each regime contains eight 18-plane acquisitions with six annotated nodes and one long vessel per volume. Standard regimes vary sampling, slab thickness, visibility at volume ends and duplicate proposals. Adverse regimes vary motion, obliquity, streaks, enhancement, contact, axial succession and blur. All include texture, noisy proposals and possible interior gaps. Matching uses greedy whole-volume IoU with annotation and birth order tie breaks. The area, center, diameter and step means pool observations with their own denominators. Each volume inherits the mandatory regime verdict. A separate 97th check covers pooled constraints. Reward requires every check. Exact truth gave zero loss within 1e-10 on all volumes. Singleton tracks, duplicate boxes, nonfinite and out-of-field outputs were rejected.

## Harbor 0.28.0

| Agent | Reward | Passed / failed | Exceptions | Verification s | Inference s | Worker peak KiB |
|---|---:|---:|---:|---:|---:|---:|""")
o=native('oracle')
native('nop')
print("""
The 600 s timeout exceeds four times 9.215278 s (36.861112 s). Oracle inference used under 2% of 480 s and less than 19% of 3 GiB. The smallest margin was motion misses, 2/48 against 5%, leaving 16.67%. The smallest continuous margin was 52.50% for missed area under motion. This is well outside the intended 15–24% range.

## Control matrix

| Control | Reward | Passed / failed | Failed groups |
|---|---:|---:|---|""")
controls={}
for name in ['nop','standalone-bypass','static','strong','competent','previous','prior-winning']:
    path=b/name/'log'
    r=controls[name]=read(path/'results.json')
    failed=', '.join(k for k,v in r['families'].items() if v['failed']) or 'none'
    if name=='standalone-bypass': failed='protected driver replacement'
    print(f"| {name} | {(path/'reward.txt').read_text().strip()} | {r['counts']['pass']} / {r['counts']['fail']} | {failed} |")
print("""
Nop discards all rows. The standalone driver emits proposal boxes directly. Static links unrefined proposals by distance and violates final overlap checks in some scans. Strong reuses the earlier independent Role B robust Gauss–Newton ellipse fit with affine background, confidence suppression, Hungarian matching and duration filtering. Competent adds a classical online test for the end of a tapered ellipsoid. It fits two equatorial widths for candidate lengths from observed length through nine and 11 possible phase offsets. A sufficiently better fit at the current length plus a shrinking tip closes the link. It returns the raw measured boxes. There is no global motion fit or final smoothing. Previous uses repair/prior_decoder.py and repair/prior.py. Prior-winning applies the archived ablation.sh measured-center change to those sources. No separately numbered round winner was identified.

## Reproduction and repair

Run these commands at repository root. The complete sources and raw results are under b-controls. The native trials are under synth/b-verify-jobs. The Harbor script replaces the two named verification jobs.

```bash
id="""+task+"""
b=authoring/$id/b-controls
docker build -t bmebench-b-$id:verify tasks/$id/environment
for c in nop standalone-bypass static strong competent previous prior-winning; do bash "$b/replay.sh" "$c"; done
docker rmi -f bmebench-b-$id:verify || true
bash "$b/harbor.sh"
```

Compare strong and competent on volumes.volume('serial', j) for j from 0 through 7, seeds 792711 through 792718. The serial pair occupies slabs 3–8 and 9–14. Simple matching merges them. The taper check resolves that failure and passes the entire suite. Check the continuous margins below before revising the public criteria. To distinguish algorithms, calibrate the public acquisition ranges and thresholds together on independent high-noise, motion and contact cohorts. Include the full competent and measured-center replays in calibration. Require two independent failures while retaining at least 15% oracle margin. The frozen suite and public limits were left unchanged.

## Exact losses and ceilings

Each score cell gives observed value / applicable maximum. Area maxima depend on the same submission’s other area loss. Misses and false positives are fractions of truth count. Center, diameter and change are in mm. Margin is 100 times one minus oracle value divided by ceiling.

| Regime | Metric | Oracle | Margin % | Strong | Competent | Prior-winning |
|---|---|---:|---:|---:|---:|---:|""")
for group,g in o['families'].items():
    for key,x in g['values'].items():
        def cell(data):
            h=data['families'][group]
            return f"{h['values'][key]} / {h['limits'][key]}"
        print('|',group,'|',key,'|',cell(o),'|',round(100*(1-x/g['limits'][key]),4),'|',' | '.join(cell(controls[n]) for n in ('strong','competent','prior-winning')),'|')
