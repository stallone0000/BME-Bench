"""Read evidence without mutating any verifier outcomes."""
import json,sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
A=D.parent
root=A.parents[1]
j=root/'synth/harbor-jobs/bme-sol-bme-210-nature-an-icelan-r0-a1-1798623918/bme-210-nature-an-icelandic-pang__FRAeVuT'
axes=['Location','Path','Minor','Mixed','Transmission','Dosage']
def load(name):
 return json.loads((D/(name+'.json')).read_text())
def regimes(r):
 return [v for k,v in r['families'].items() if k.startswith('regime_')]
def scopes(r):
 return regimes(r)+[r['families']['pooled_sla']]
def digests(r):
 return [v['output_sha256'] for v in regimes(r)]
def margins(r):
 return [v['headroom_pct'][m] for v in scopes(r) for m in axes]
def failures(r):
 return sum(not v['passed'] and 'metrics' in v for v in regimes(r))
def metrics(v):
 return ' | '.join(f"{v['metrics'][m]:.6f}" for m in axes)
def table(row):
 return '| '+' | '.join(str(k) for k in row)+' |'
def span(h):
 return f"{min(h):.2f}–{max(h):.2f}%"
replay=load('replay')
record=json.loads((j/'verifier/results.json').read_text())
assert replay['reward']==1
assert len(replay['cases'][-13:])==13
for v,w in zip(replay['cases'][-13:],record['cases'][-13:]):
 assert v['id']==w['id']
 for m in axes:
  if m!='Mixed': assert v['metrics'][m]==w['metrics'][m]
dev=load('dev_blind')
fresh=load('fresh_blind')
assert digests(fresh)==digests(load('fresh_blind_repeat'))
assert load('fresh_blind_repeat')['reward']==1
assert digests(dev)==digests(load('dev'))==digests(load('dev_repeat'))
assert digests(load('fresh_sealed'))==digests(load('fresh_sealed_repeat'))
runs=[dev,fresh,load('confirm')]
def binding(r):
 return list(r['families']['pooled_sla']['headroom_pct'].values())+[min(v['headroom_pct'][m] for v in regimes(r)) for m in axes]
for r in runs:
 assert r['reward']==1 and len(margins(r))==42
 assert min(margins(r))>=15 and max(margins(r))<=28
 assert min(binding(r))>=15 and max(binding(r))<=24
 assert r['elapsed_sec']<=580/4
 assert max(v['metrics']['runtime_sec'] for v in regimes(r))<=150/4
 assert r['families']['source_integrity_and_anti_bypass']['compile_sec']<=30
 assert [v['limits'] for v in scopes(r)]==[v['limits'] for v in scopes(dev)]
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
wrong=[load('r0_winner_locked' if n=='r0_winner' else n) for n in controls]
for r in wrong: assert r['reward']==0
recheck=load('recheck')
assert len(recheck)==6 and all(x['reward']==0 for x in recheck.values())
for r in wrong[:3]:
 assert r['families']['source_integrity_and_anti_bypass']['passed']
 assert all(len(v.get('output_sha256',''))==64 or 'timeout' in v.get('detail','') for v in regimes(r))
 assert failures(r)>=4

strong=load('strong_competent_baseline_repeat')
assert strong['reward']==0 and failures(strong)==5 and digests(strong)==digests(wrong[1])
assert [v['limits'] for v in scopes(strong)]==[v['limits'] for v in scopes(dev)]
assert wrong[1]['families']['boundary_and_stability_suite']['passed']
result=[]
def write(x=''):result.append(x)
write('''# Role A · Round 1 · Barcoded pangenome mapping

## System and scope

This is one CPU-only C++17 mapper task on the ARM64 compbio-gpu base. The assay uses simulated DNA. The upstream source record and exact commit are in PROVENANCE.md. The fixed driver retains the canonical rolling minimizers, tie and final-flush logic, mate reversal and log-space normalization. It now reads capture calibration for each ordered partition. The two existing extension points remain the only editable code. The public workspace has one three-fragment shape and probability check.

Round 0 treated fragments as independent observations given each genome. Round 1 couples amplified paired fragments through one or two fixed captured templates per barcode. Changing a candidate genotype changes the capture normalizer across all competing loci. Returning to a previous template restores the same column. A locked link cannot change origin. Evidence from other fragments within the partition and relatives within the trio therefore affects the same origin probabilities. This is offline inference. There is no claim of temporal causality or clinical validation. Six separate regimes cover conversion-like sharing, structural variation, dense switching, quality decay, compound noise and four-locus paralogy.

The two-template process, dosage-weighted capture and mixed-fragment stress metric are benchmark extensions. The reference sums quality-dependent single indels near the anchor and applies an approximate span weight. It marginalizes the two-state trajectories, sums over diploid configurations and integrates the two parents through the child. A small evidence floor, likelihood clipping and final probability smoothing stabilize missing anchors and extreme inputs. The sequence model is approximate. The oracle has no seed or regime branch.

## Calibration and controls

The first pilot showed that a loss on all doublets could hide incorrect assignments in linked stretches. Mixed now covers linked observations in partitions with two observed true columns. The published formula is in the contract. Pilot files used provisional ceilings and are excluded from the pass matrix. Development and a second root determined the initial ceilings by dividing the mean loss by 0.805 and rounding to four decimals. A third root gave 24.84% headroom for Mixed in regime 0. That root became calibration data. Its result is retained in fresh.json. The corresponding ceiling changed from 0.2165 to 0.2117. A fourth root gave 14.17% on Minor in regime 0. It too was reclassified as calibration, and the corresponding ceiling moved from 0.2794 to 0.2840. A fifth root exposed variation in the number and difficulty of rare template draws. Its minimum margin was 12.60%. After adding it to calibration, the Minor ceilings for regimes 0 and 2 became 0.2860 and 0.3620 respectively. The next calibration check gave 24.08% for Minor in regime 1. Its ceiling moved from 0.2284 to 0.2275. The following root gave 13.64% in the same cell. The final ceiling of 0.2320 covers the more difficult draws. All intermediate reference runs passed every task acceptance gate. Evaluating the earlier calibration results under the final limits gives a 15.27–25.26% range, including one nonbinding calibration value above 24%. See spread.py for the complete record. The changes address the authoring margin band. No changes were made to workload, scoring formulas or inference during these adjustments. The final holdout had not been generated when the last ceiling was fixed.

The final verifier checks all 42 inclusive limits, deterministic isolation, boundary stability, fixed files, editable prefixes and a clean build. Each regime has 3,600 independent families. Pooling uses observation counts. Headroom is 100 × (limit − error) / limit. The two-worker verifier imposes a 580 s internal wall budget, 150 s per process, 120 s to compile, 2700 MiB per process and 192 MiB per output. The outer budget is 600 s. Only original source files enter the clean build. This integration check is not a security sandbox.

## Reference validation

| Suite | Reward | Families | Fragments | Minor | Mixed | All 42 margins | Elapsed s | Longest regime s | Overall factor |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|''')
for name,r in zip(['Dev','Fresh','Confirmation'],runs):
 p=r['families']['pooled_sla']['metrics']
 write(table([name,r['reward'],21600,p['n_frag'],p['n_minor'],p['n_mixed'],span(margins(r)),r['elapsed_sec'],max(v['metrics']['runtime_sec'] for v in regimes(r)),f"{580/r['elapsed_sec']:.2f}×"]))
write()
for n,r in zip(['Dev','Fresh','Confirmation'],runs):
 write(f"{n} pooled and tightest local margins span {span(binding(r))}.")
write('''
For each axis, the binding checks are its pooled margin and its smallest local margin. Every local margin is reported in the table below. Two nonbinding local margins exceeded 24%. Minor in regime 5 of the first holdout reached 25.72%, and Minor in regime 2 of the confirmation reached 24.80%. Both were below the absolute 28% ceiling. The confirmation used the same limits and generator with root 0xB07035462A.

Each of the six output files matched its SHA-256 on development, fresh holdout and calibration repeats. All suites additionally repeat an isolated family and compare it to the batched result. The development output hashes also match both earlier runs before the scoring-only adjustments. Independent direct enumeration of all 256 small ordered trios and binary trajectories matched the reference within 1e-9, including the reference floors. The private audit also replicated 192 trios byte for byte and checked the truth and metadata of 1,953 partitions containing 22,971 fragments. A 118-pair coverage probe logged 251 upstream sketch flushes, 118 reverse complements, 14,160 Phred conversions and 236 log normalizations. The private audit checks all six losses on perfect and perturbed predictions and rejects malformed rows.

| Suite and scope | Location | Path | Minor | Mixed | Transmission | Dosage | Margin range |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for name,r in zip(['Dev','Fresh','Confirmation'],runs):
 for i,v in enumerate(scopes(r)):
  write(table([name+' '+str(i if i<6 else 'pooled'),metrics(v),span(v['headroom_pct'].values())]))
write('''
## Negative controls

| Candidate | Reward | Regimes over limit | Pooled location | Path | Minor | Mixed | Transmission | Dosage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for name,r in zip(controls,wrong):
 write(table([name,r['reward'],failures(r) if failures(r) else 'source gate',metrics(scopes(r)[-1]) if 'metrics' in scopes(r)[-1] else '— | — | — | — | — | —']))
write('''
The two recovered translation units under a-controls/r0_winner come from both original heredocs and four patches in the Harbor session. The archived verifier awarded 1.0 with all 65 displayed losses equal to the recorded winner. The same source compiled with the new fixed driver. Its outputs also violated the locked-link constraint in a boundary probe. Each completed regime independently rejects it on measured accuracy. The strong baseline uses the reference alignment, capture weights, doublet selection and full joint trio posterior. It assumes independent template assignment between locked blocks, a well-mixed partition model. The static method combines single-pair evidence with allele frequencies and read support. The standalone control builds and smoke-tests a complete external mapper while leaving the submitted sources unchanged. The no-op builds the starter. Both are rejected at source integration.

| Regime | Winner failed axes | Strong failed axes | Static failed axes |
|---|---|---|---|''')
for i in range(6):
 v=[regimes(r)[i] for r in wrong[:3]]
 write(table([i]+[', '.join(m for m in axes if x['metrics'][m]>x['limits'][m]) or 'none' if 'metrics' in x else 'timeout' for x in v]))
diag=load('diagnostic')
assert diag['ok'] and all(diag[m]>regimes(dev)[4]['limits'][m] for m in axes)
write()
write('Supplemental regime 4 winner errors in table order were '+', '.join(f"{diag[m]:.6f}" for m in axes)+'. All six exceed the published limits.')
write('''
The two 1,800-family batches in diagnostic.sh are supplemental. They use the identical 3,600 regime 4 families and concatenate the outputs before grading. They receive no separate reward and do not replace the official timeout.

The controls used the same fixed development inputs, mapper interface, formulas and resource bounds. The second winner run and strong baseline were started before the last three Minor adjustments. The supplemental original run also predates the Mixed adjustment. The final strong_competent_baseline_repeat run verified the same five regime failures and identical output hashes with the final limits. The Docker recheck verifies that only limits changed, recomputes every available decision against the final table, rejects any rounding ambiguity within 1e-6, and requires four independent accuracy failures per numerical control in at least one run. The original results are retained unchanged. In the preliminary r0_winner run, the original solver exceeded every accuracy limit in regimes 0, 1, 2, 3 and 5. Regime 4 timed out. The table records the second run separately. A timeout is never counted as an accuracy failure. No pooled loss is inferred from incomplete output.

## Evidence

The final development run is dev_blind, the holdout is fresh_blind, and the recovered winner run is r0_winner_locked. Other controls use their names. The r1 directory holds the Docker launchers, frozen checksums, audit sources, logs and JSON results. Rebuild the task environment with the exact Round 1 tag used in r1/run.sh before replay. The default generator root is 0x7746203012. The final holdout root is 0xAA1256D809. Only the seed literal changes in the temporary verifier copy. The Docker runner uses automatic removal, two CPUs, all four thread caps, no network and a 4 GiB container. Public hashes are in PUBLIC-HANDOFF.md. Earlier B and C reports describe Round 0.''')
(A/'A-REPORT.md').write_text('\n'.join(result)+'\n')
status=json.loads((A/'A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=failures(wrong[1]),strong_baseline_multi_axis_failed_regimes=sum(sum(v['metrics'][m]>v['limits'][m] for m in axes)>=2 for v in regimes(wrong[1])),r0_replay_reward=1.0,r0_winner_reward=0.0,dev_reward=1.0,fresh_reward=1.0,headroom_pct=[min(margins(dev)+margins(fresh)),max(margins(dev)+margins(fresh))],minimum_overall_runtime_factor=round(580/max(r['elapsed_sec'] for r in runs),2),evidence='r1/',controls=dict.fromkeys(controls,0.0))
status.update(confirmation_reward=runs[2]['reward'],binding_headroom_pct=[min(min(binding(r)) for r in runs),max(max(binding(r)) for r in runs)],headroom_pct=[min(min(margins(r)) for r in runs),max(max(margins(r)) for r in runs)],r0_winner_timed_out_regimes=[4])
status['real_system_mechanisms']=status['real_system_mechanisms'][:3]+['Dosage-weighted partition capture and barcode collision','Ordered two-template selection with locked origin links']
(A/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
