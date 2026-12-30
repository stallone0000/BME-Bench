from pathlib import Path
import datetime,json
base=Path(__file__).resolve().parent
a=base.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p): return json.loads(p.read_text())
def native(method):
    trial,=(jobs/(a.name+'-'+method)).glob('*/result.json')
    d=read(trial)
    assert d['exception_info'] is None and d['reward_valid']
    v=d['verifier']
    seconds=(datetime.datetime.fromisoformat(v['finished_at'].replace('Z','+00:00'))-datetime.datetime.fromisoformat(v['started_at'].replace('Z','+00:00'))).total_seconds()
    root=trial.parent/'verifier'
    return read(root/'results.json'),(root/'reward.txt').read_text().strip(),seconds
oracle,r,sec=native('oracle')
nop,nr,ns=native('nop')
assert r=='1.0' and nr=='0.0'
def local(name): return read(base/(name+'.json'))
def metrics(data): return [x for x in data['cases'] if 'value' in x]
strong=local('strong')
assert metrics(strong)==metrics(local('repeat'))
assert metrics(oracle)==metrics(local('oracle'))
assert not strong['counts']['fail']
text=f"""# Role B independent verification

**Needs Role A repair.** The preconditioned joint TV control earned 1.0 twice. It passed every individual and pooled ceiling across all six families. The required separation is at least two failing axes or regimes. The largest pooled advantage for the oracle was stripe recovery. The control achieved slightly lower pooled projection error. The public score therefore admits a conventional joint reconstruction despite the failure of the earlier controls.

## Independence and physical model

I reviewed the public files and matched all 13 hashes before authoring. I found no identifying citations, private paths, hosts or mirror links. The authorized ARM64 imaging image defaults to root. The task explicitly requests CPU execution with zero GPUs. The frozen transformer, conditional and null guidance, flow path and four prior updates execute in the grader on real fan-beam operators. The source record describes upstream adaptations and synthetic weights. This tests phantom reconstruction, with no claim of clinical efficacy.

I moved the prior tests and records unopened to b-previous and froze the new tests in blind-freeze.sha256 before invoking Harbor or consulting private solver material. I made no changes to the suite after seeing results. The previous report documented a failed oracle and no winning TV submission. I evaluated the archived pre-repair optimizer with its compatible detector as well as both previous TV schedules.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Verifier seconds | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | {r} | 224 | 0 | {sec:.6f} | 0 |
| nop | {nr} | 2 | 2 | {ns:.6f} | 0 |

The 600 s allowance is {600/sec:.2f} times oracle verification. The native oracle peaked at {oracle['cases'][-1]['peak_bytes']:,} sampled bytes. The watchdog samples cgroup anonymous and shared memory at 50 ms intervals with a 3 GiB ceiling. Short spikes and file-backed pages can escape this estimate. An offline Docker repeat reproduced all 78 oracle metrics exactly. The supplied task.toml omits an explicit allow_internet setting. Independent Docker runs used network isolation. Harbor's host-side cost map lookup fell back to a local copy. Grading requires no downloads.

## Mandatory checks

The verifier checks eight public digests, imports trusted modules from fresh copies and launches the supplied worker as UID 65534 with only geometry and the two submitted files alongside it. No workspace outputs enter scoring. Each stage tests physical bounds, exact support and missing-view locks, plus independently generated full-domain Gaussian forward and transpose probes. The final image follows the fourth sampler call. A separate inner-product check across all scans found maximum absolute discrepancy 2.274e−12. The largest oracle probe error was {max(x['error'] for x in oracle['cases'] if 'error' in x):.4g} against 1e−7.

Each family carries 36 mandatory checks, split equally across two scans. Each scan contributes four physics checks, eight probes and six individual metrics. Six pooled ceilings and two execution checks bring the total to 224. Early exits count only reached checks and execution failures. Every failure vetoes reward. The contract defines valid acquisitions only. The malformed control submits a nonfinite image. I also triggered the deadline signal during a blocked worker call.

| Scans | Regime | Perturbation |
|---|---|---|
| 1–2 | wrap | Staggered jittered angles spanning a revolution boundary |
| 3–4 | dropout | Locked view and adjacent missing blocks |
| 5–6 | stripe | Five persistent excursions of magnitude 1.32 |
| 7–8 | impulse | Signed outliers at elevated probability |
| 9–10 | change | Local lesion contrast and position shift |
| 11–12 | drift | Abrupt reversing drift with clipping and noisy readback |

The independent draw uses 48 and 56 pixel grids with 38–40 views. It leaves the larger and more undersampled part of the public domain untested. All scans include paired heterogeneous anatomy, separable response, channel bias and dose-dependent noise.

## Control results

| Method | Pass | Fail | Reward | Failed acquisition families |
|---|---:|---:|---:|---|
"""
for name in ['nop','standalone-bypass','static','strong','repeat','archived','extended','previous','malformed','hang']:
    data=local(name)
    counts=data['counts']
    reward=(base/(name+'.reward')).read_text().strip()
    failed=[f for f,v in data['families'].items() if f not in ('execution','pooled') and v['fail']]
    detail=', '.join(failed) or 'none'
    if counts['total']<224: detail+=' (early exit)'
    text+=f"| {name} | {counts['pass']} | {counts['fail']} | {reward} | {detail} |\n"
text+="""
Nop returns the wrong transpose shape after failing its first forward probe. The standalone control ignores physics and emits constant tissue with zero probes. Static holds encoder drift and zero offsets fixed. Strong uses the archived independent solver with tighter TV smoothing, a revised offset penalty, scaled offset coordinates and 450/550/650/800 bounded L-BFGS-B iterations. It jointly fits latent material, shifts and channel offsets with heteroscedastic pseudo-Huber residuals, known blur, spatial and section TV and prior feedback. No oracle optimizer code enters strong.py. Repeat reproduced all its metrics exactly. Extended changes only archived iteration limits to 700/800/900/1100. Previous uses repair/original.py.

## Continuous margins

Headroom equals 100 × (1 − oracle error / ceiling). Worst denotes the maximum of the twelve individual errors. All margins exceed 15%. Even the tightest exceeds the preferred 24% upper target.

| Metric | Scope | Ceiling | Oracle | Strong | Oracle headroom |
|---|---|---:|---:|---:|---:|
"""
for m in [x['name'] for x in metrics(oracle) if x['family']=='pooled']:
    for scope in ['pooled','worst']:
        def selected(d):
            return max((x for x in metrics(d) if x['name'].split('/')[-1]==m and (x['family']=='pooled')==(scope=='pooled')),key=lambda x:x['value'])
        x,y=selected(oracle),selected(strong)
        text+=f"| {m} | {scope} | {x['limit']} | {x['value']:.12g} | {y['value']:.12g} | {100*(1-x['value']/x['limit']):.2f}% |\n"
text+="""
## Repair and reproduction

Role A should re-evaluate discrimination over the full advertised sampling range with the passing control retained. Check sensitivity to larger grids and lower view counts and independently verify calibration and image recovery margins before another blind run. Keep public ceilings synchronized with any revisions.

Run bash b-controls/native.sh from the authoring directory for native trials. Run bash b-controls/run.sh nop standalone-bypass static strong repeat archived extended previous malformed oracle for network-isolated checks. The recorded hang result used an injected SIGALRM. Raw measurements are in b-controls and the two native job directories under synth/b-verify-jobs.
"""
(a/'B-REPORT.md').write_text(text)
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=[
'Strong joint TV baseline and its repeat both scored 1.0 (224/224), failing zero axes and zero families. Pooled stripe RMSE was 0.019602842824855513 versus oracle 0.010048099595035777 and ceiling 0.026. Pooled edge RMSE was 0.003622185259197865 versus oracle 0.0032784649025360863 and ceiling 0.0047. See B-REPORT.md for all twelve comparisons.'
]),indent=2)+'\n')
