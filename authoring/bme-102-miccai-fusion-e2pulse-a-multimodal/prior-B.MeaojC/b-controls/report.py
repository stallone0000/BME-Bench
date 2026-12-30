from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent
read=lambda p:json.loads(p.read_text())
jobs=Path('synth/b-verify-jobs')
report=['''# Independent verification of two-camera pulse recovery

**Disposition — needs_a_repair.** A classical multiscale estimator passes the frozen benchmark. The single-scale estimator misses only one of 142 checks. The requested discrimination gate fails even though the native oracle and nop rewards are correct.

## Scope and independence

I checked the handoff digests, public source, binary strings and Dockerfile. No provenance or machine identifiers surfaced. The authorized imaging base inherits root. The task explicitly uses CPU and zero GPUs. The upstream dataset and dual-encoder network with channel excitation, attention and skip connections are present. No generic training or prediction file can substitute for the two methods and frozen decoding path.

The prior verifier, controls and reports were moved aside unread before design. I calibrated the pulse model using the public decoder on clean inputs. The initial hashes in b-controls/freeze.sha256 precede solution inspection. An initial transport stall required switching the parent from a timed pipe write to a private sensor file descriptor. Only judge.py changed. The final hashes in b-controls/final.sha256 cover both completed Harbor runs and controls. No acquisition, score or threshold changed after the initial freeze.

## Hidden workload

The independent generator uses seed components 702519, regime and replicate. Five records per regime vary beat spacing, pulse asymmetry, rebound, delay, heteroscedastic noise and signed calibration. The clean pulse distribution is narrow at 63–65 samples per nominal beat. This limits evidence about difficulty at other heart rates. The 12 regimes test high nuisance motion, elevated wrist noise, elevated facial noise, reversing delay reaching ±5, regional dropout, wrist outage, facial outage, shared upstroke gaps, shared rebound gaps, wrist pulse-like artifacts, facial pulse-like artifacts and combined disturbances.

Each regime carries equal weight. Each has five record integrity checks and six mean error checks. Six pooled checks and four execution checks bring the total to 142. All are mandatory. Invalid output, wrong length, nonfinite values, offset violations, crashes and timeouts fail closed. The public contract specifies valid sensor records only. No invented malformed sensor inputs are scored.

The unprivileged worker runs both methods in shuffled order with an interleaved exact replay. Only sensor data enters the worker. The parent verifies frozen hashes and method definitions, then decodes fresh bounded binary responses with the independent network. The tests directory is restricted during execution. The resource check monitors peak worker RSS, not aggregate simultaneous child memory. The worker shares the Harbor container and is not a complete hostile-code sandbox.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Verify seconds | Exceptions |
|---|---:|---:|---:|---:|---:|''']
def row(*fields):report.append('| '+' | '.join(map(str,fields))+' |')
for agent in ['oracle','nop']:
 job=jobs/(a.name+'-'+agent)
 trial=next(job.glob('*/result.json'))
 v=read(trial)['verifier']
 seconds=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
 p=trial.parent/'verifier'
 data=read(p/'results.json')
 row(agent,(p/'reward.txt').read_text().strip(),data['counts']['pass'],data['counts']['fail'],seconds,0)
 if agent=='oracle':
    oracle=data['cases']
    ratio=600/seconds
report.append(f'''
The 600 s timeout is {ratio:.2f} times the oracle verification duration. Timings use Harbor trial verifier timestamps. Both final jobs reported zero errors. Run b-controls/harbor.sh from the repository root to reproduce.

## Control matrix

| Control | Pass | Fail | Total executed | Reward |
|---|---:|---:|---:|---:|''')
for mode in ['nop','standalone-bypass','static','strong','multiscale']:
 p=b/mode
 c=read(p/'results.json')['counts']
 row(mode,c['pass'],c['fail'],c['total'],(p/'reward.txt').read_text().strip())
report.append('''
The starter and standalone predictor stop at the missing pipeline. Static uses weighted demixing with zero delay. Strong uses robust spatial regression, delay fitting on short integrated differences and a robust sparse reconstruction with a third-difference penalty. Multiscale uses five difference spans and Cauchy refinement. It uses no contact labels, generator constants or learned weights. Run b-controls/run.sh from the repository root. Per-case JSON is retained under each control. No previous-round strategy was identified.

## Continuous errors

Headroom equals 100 × (limit − oracle) / limit. Worst rows take the maximum of each method across the twelve group means independently. Values are rounded for display only.

| Scope | Error | Limit | Oracle | Headroom | Strong | Multiscale |
|---|---|---:|---:|---:|---:|---:|''')
sets=[oracle]+[read(b/m/'results.json')['cases'] for m in ['strong','multiscale']]
def metric(cases,name,scope):
 return max(c['value'] for c in cases if c['name']==name and (c['family']=='pooled')==(scope=='pooled'))
defects=[]
for scope in ['pooled','worst regime']:
 for c in oracle:
    if 'limit' not in c or c['family']!=('pooled' if scope=='pooled' else 'field_motion'):continue
    n=c['name']
    o,s,m=[metric(x,n,scope) for x in sets]
    limit=c['limit']
    row(scope,n,limit,f'{o:.9g}',f'{100*(1-o/limit):.2f}%',f'{s:.9g}',f'{m:.9g}')
    if scope=='pooled': defects.append(f'{n} oracle {o}, multiscale {m}, limit {limit}')
report.append('''
| Other bound | Limit | Oracle maximum | Headroom |
|---|---:|---:|---:|''')
for j,(n,limit) in enumerate([('Absolute pulse',3.1),('Absolute step',.76),('Peak count difference',1),('Worker seconds',570),('Worker KiB',3145728)]):
 o=max(c['integrity'][j] for c in oracle if 'integrity' in c) if j<3 else oracle[j-2][['seconds','peak_kib'][j-3]]
 row(n,limit,o,f'{100*(1-o/limit):.2f}%')
o,s,m=[next(c['value'] for c in x if c['family']=='combined' and c['name']=='registration') for x in sets]
reason=f'Combined registration in ms was {o} for the oracle, {s} for single-scale and {m} for multiscale against 2.85. Single-scale failed only this check.'
report.append('\n'+reason+'''

The ±5 offset domain is an inclusive output validity rule. The reversal family deliberately reaches that boundary. It is not an error SLA.

## Repair recommendation

Reassess difficulty with a broader documented range of beat intervals and morphology, and stronger overlapping motion and missingness. Check clean decoder accuracy before choosing new limits. Repeat blind verification with both controls. This result establishes a weakness on the tested distribution only.''')
(a/'B-REPORT.md').write_text('\n'.join(report)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=['COMPETENT_BASELINE_PASSES: multiscale scored 1.0 (142/142). Pooled comparisons — '+', '.join(defects),reason]),indent=2)+'\n')
