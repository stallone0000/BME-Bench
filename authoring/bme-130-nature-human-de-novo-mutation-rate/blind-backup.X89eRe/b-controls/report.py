from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent
name=a.name
def native(agent,reward):
    job=Path('synth/b-verify-jobs')/(name+'-'+agent)
    assert json.loads((job/'result.json').read_text())['stats']['n_errored_trials']==0
    trial=next(job.glob('*/result.json'))
    data=json.loads(trial.read_text())
    assert data['exception_info'] is None and data['reward_valid']
    v=trial.parent/'verifier'
    assert float((v/'reward.txt').read_text())==reward==data['verifier_result']['rewards']['reward']
    start,end=[datetime.fromisoformat(data['verifier'][k]) for k in ('started_at','finished_at')]
    return json.loads((v/'results.json').read_text()), (end-start).total_seconds()
o,sec=native('oracle',1)
n,ns=native('nop',0)
def private(mode):
    return json.loads((b/(mode+'.log')).read_text().split('\n',1)[1])
s=private('strong')
j=private('joint')
diff=max(abs(c['value']-d['value']) for c,d in zip(o['cases'],j['cases'],strict=True))
assert diff<1e-10 and sec*4<=600
assert o['counts']['pass']==78 and n['counts']['fail']==78
r=f"""# Round 0 independent verification

All 78 mandatory gates passed for both the native oracle and a separately implemented joint forward-backward solver. The largest absolute loss difference was {diff:.4g}. All four wrong controls received zero. There is no previous round to replay.

## Independence and integration

I checked the nine public SHA-256 hashes against PUBLIC-HANDOFF.md and reviewed the contents for identifying information. No provenance leaks or ambiguous scoring rules surfaced. I moved the preexisting tests unopened into the private preexisting.SRQvPN directory. I wrote the generator, scoring, runner and independent probability model before opening the solution. The frozen hashes are in b-controls/freeze.sha256.

The image uses bmebench-base-compbio-gpu:arm64 with inherited root. The public contract and GPU count specify CPU. After freezing, I checked upstream revision e12aca6b49ee7208952467db4a2a9e2f79b98efb and the inheritance-vector and tandem-repeat helpers. The installed pipeline uses sibling subsets, complement and transition operations and a vectorized specialization of both diploid assignments.

The grader checks source integrity, stages three regular files in a fresh directory and runs panel.run under an unprivileged UID. The worker checks protected code objects, profiles operator calls, supplies read-only arrays and returns fixed-length float64 data. Truth stays in the parent. The grader checks shapes, bounds, normalization, interval feasibility, zero starts and exact depth sentinels before scoring. The worker has a 580 s guard within the 600 s verifier budget. It uses one numerical library thread. The grader samples the worker's Linux resident high-water mark every 50 ms against 3 GiB. This check can miss a spike immediately before exit. Call tracing verifies execution but cannot establish how much each intermediate influenced the answer.

## Workloads and scoring

NumPy default_rng uses [831071, regime index, replicate] in cohort.py order. Each regime contains six independent chromosomes. The 72 panels include 2–160 rows, 2–6 siblings, zero-switch intervals, depth 9 and 10, missing measurements, tied alleles, uninformative orientation and extreme assay outliers. The generator samples the specified model directly. No malformed panel is required of a candidate.

| Regime | Challenge |
|---|---|
| linked | Varying sibship size and minimum-length boundary |
| phase | Frequent shared marker reversals |
| desert | Nine consecutive missing marker rows per 23 |
| hotspots | Alternating low and high recombination probabilities |
| slippage | Shared primary offsets |
| dropout | Both observations can come from one allele |
| stutter | Broad primary error distribution |
| single | Sparse orthogonal confirmation |
| collision | Overlapping parental lengths and event aliases |
| orientation | Equal parental assignment priors |
| depth | Increased child and parent exclusions |
| asymmetric | Side-specific maps and alternating event parent priors |

Six ratios per regime plus six pooled ratios use summed counts before division. Rate errors are absolute within each chromosome and motif band. A tied nonzero maximum selects the first class, with 0.5 included. A zero call denominator fails. A hard failure invalidates the whole submission. An independent joint model guided workload calibration with fixed contract limits before solution access.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Exceptions | Verification seconds |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 78 | 0 | 0 | {sec:.6f} |
| nop | 0.0 | 0 | 78 | 0 | {ns:.6f} |

The 600 s timeout is {600/sec:.2f} times the oracle verifier interval from the trial timestamps. Oracle worker peak was {o['sampled_peak_kib']} KiB. Job evidence is under synth/b-verify-jobs/{name}-oracle and the corresponding -nop directory.

## Controls

| Submission | Passed | Failed | Reward |
|---|---:|---:|---:|
"""
for mode in ['nop','standalone-bypass','static','strong','joint']:
    x=private(mode)['counts']
    assert (x['fail']==0)==(mode=='joint')
    r+=f"| {mode} | {x['pass']} | {x['fail']} | {float(x['fail']==0)} |\n"
r+="""
The untouched starter failed the extension check. The compilable standalone marker estimator replaced panel.py and failed integrity. The static control uses per-row marker states and the minimum primary assignment residual. The strong control smooths the full marker sibling states with shared flips and exact transition marginals. It integrates the resulting child marginals into a multilocus analysis with per-row shared orientation and offset, dropout, both assays, descendants and all event classes. It omits repeat feedback into the marker HMM and factorizes sibling inheritance for repeat inference. It passed all four event-related axes but missed inheritance and crossover in 11 regimes and pooled. The separate joint solver couples both sides and all siblings throughout smoothing.

To reproduce from the repository root run `bash authoring/"""+name+"""/b-controls/replay.sh` and remove the manual verification image afterward. The private negative.sh harness also tested deliberate exceptions, NaNs, bad masks and wrong shapes. All four produced valid 0/78 results and zero reward.

## Quantitative comparison

Margins use 100 × (ceiling − oracle) / ceiling. Display rounding does not affect scoring.

| Scope | Loss | Oracle | Strong | Ceiling | Margin |
|---|---|---:|---:|---:|---:|
"""
for c,d in zip(o['cases'],s['cases'],strict=True):
    margin=100*(1-c['value']/c['limit'])
    assert margin>=15
    r+=f"| {c['family']} | {c['axis']} | {c['value']:.10f} | {d['value']:.10f} | {c['limit']} | {margin:.2f}% |\n"
(a/'B-REPORT.md').write_text(r)
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=name,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,oracle_verify_sec=sec,total_hidden_cases=78,wrong_controls_failed=4,independent_oracle_verified=True),indent=2)+'\n')
