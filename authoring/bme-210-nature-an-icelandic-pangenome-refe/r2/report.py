from pathlib import Path
import json, re, runpy, hashlib
base=Path(__file__).resolve().parent
a=base.parent
task=a.parent.parent/'tasks'/a.name
g=runpy.run_path(str(task/'tests/grade.py'))
axes=g['METRIC_NAMES']
limits=g['LIMITS']
oracle=['dev','dev_repeat','fresh','fresh_repeat']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','ungapped']
read=lambda name:json.loads((base/(name+'.json')).read_text())
def hr(d):
 return [v for row in d['headroom_pct'].values() for v in row.values()]
def errs(d,scope):
 return sum((not c['pass']) and c['family']==scope and c['name'] in axes for c in d['cases'])
def failed(d,count=1):
 return sum(errs(d,'regime_'+str(i))>=count for i in range(6))
def elapsed(d):
 return d['timings']['total_elapsed_sec']
def max_run(d):
 return max(v for k,v in d['timings'].items() if k.endswith('_run_sec'))
def pooled(d):
 return ' | '.join(f'{x:.5f}' for x in d['metrics']['pooled'].values()) if d['metrics'] else ' | '.join(['—']*6)
for line in (base/'frozen.sha256').read_text().splitlines():
 val,name=line.split()
 assert hashlib.sha256((task/name).read_bytes()).hexdigest()==val
assert read('replay')['reward']==1
for name in oracle:
 d=read(name)
 assert d['reward']==1 and d['counts']['pass']==72
 assert d['metrics']==read(name.split('_')[0])['metrics']
 assert len(hr(d))==42 and min(hr(d))>=15 and max(hr(d))<=24
 assert elapsed(d)<=145 and max_run(d)<=37.5
for name in controls:
 d=read(name)
 print(name,d['reward'],failed(d),errs(d,'pooled'),d['counts'])
 assert d['reward']==0
assert failed(read(controls[1]),2)>=4
assert all(errs(read(controls[0]),k)==6 for k in limits)
assert all(c['pass'] for c in read(controls[1])['cases'] if c['name'] not in axes)
total=580/max(elapsed(read(n)) for n in oracle)
single=150/max(max_run(read(n)) for n in oracle)
allhr=hr(read('dev'))+hr(read('fresh'))
bounds=[min(allhr),max(allhr)]
print(bounds,total,single)
seed=(base/'fresh.seed').read_text().strip()
status=json.loads((a/'r1/A-STATUS.json').read_text())
for k in list(status):
 if k.startswith('r0_'): del status[k]
status.update(round=2,status='ready_for_b',r1_replay_reward=1.0,r1_winner_reward=0.0,
              controls={x:read(x)['reward'] for x in controls},
              wrong_controls_failed=len(controls),strong_baseline_failed_regimes=failed(read(controls[1])),
              strong_baseline_multi_axis_failed_regimes=failed(read(controls[1]),2),
              headroom_pct=bounds,binding_headroom_pct=bounds,minimum_overall_runtime_factor=round(total,2),
              minimum_invocation_factor=round(single,2),evidence='r2/',verification_runs={n:read(n)['reward'] for n in oracle},
              families_per_regime=g['FAMILIES_PER_REGIME'],checks=72,accuracy_limits=42,
              fresh_xor=seed,dev_reward=1.0,fresh_reward=1.0,confirmation_reward=1.0)
status['real_system_mechanisms'][-2:]=['Capture without replacement from a diploid cell','Ordered barcode switching and persistence of the terminal template across pulses','Per-member inventory consistency with parental and child dosage']
r=f"""# Role A verification for Round 2

Task `{a.name}` · T05_CSB · compbio-gpu · CPU-only Linux ARM64

## Scope and source

Read the full prior B report. Its repair kept ordered switching and indel-sensitive homologous regions. The archived solver already handled those, including uncertainty in the family genotype. The material change here is loss of independence between barcodes even **conditional on the entire genotype**.

Each pulse spends a physical copy from a single cell, even if the new copy never emits. A collision begins on the preceding terminal molecule and can propagate that same molecule over several interleaved pulses. Later draws depend on which physical copies were removed. A child train constrains the transmitted copies in both parents. Observations of known fresh draws give a per-column lower bound on predicted dosage, with equality in completely washed trains. The six losses include terminal depletion and high-collision junctions. The verifier measures the inventory residual separately so a violation does not hide the numerical performance.

The assay and its numerical laws are synthetic benchmark extensions. See PROVENANCE.md for the paper, upstream paths and scope. Rechecked upstream HEAD `{status['commit_sha']}`. The existing ABI, C++ driver, native sketch kernel, reverse complement, Phred and log normalization are preserved. The two-family coverage sample in r2/audit.log exercised 24,596 sketch updates, 354 cache initializations, 168 reverse complements and 18,500 Phred conversions. No patient data or download was used.

## Reference and independent check

The sequence stage uses the nominated diagonals and their one-base shifts, Phred mismatch and insertion weights, a Gaussian span weight and start multiplicity. It approximates span normalization and missing placements. The family stage adds a small evidence floor and sums latent trajectories given a genotype. A pulse supplies terminal-specific likelihoods for the two template identities. A train carries the spent subset and terminal physical copy. The trio uses unordered diploid likelihoods joined through ordered transmitted labels. The backward calculation distributes mass to individual reads. Genotype contributions below 1e-14 posterior mass can be skipped in the origin pass.

An independent direct enumeration in r2/audit.cpp checks the family stage with the same evidence floor over 256 ordered trios, physical permutations and all wash, stay and switch outcomes, including homozygotes and locked links. Across 497,664 member trajectories the maximum marginal difference was 1.89e-15. This check isolates family inference from anchor uncertainty.

## Frozen Docker evaluation

All final runs used the task image built under the requested r2 tag, disabled networking, 4 GiB, two CPUs, four thread caps of two, automatic removal and an exit cleanup trap. The full task file manifest appears in r2/frozen.sha256. The entrypoint was tests/test.sh with the candidate or solution installed before clean staging. The starter and solved public checks use only the same three-fragment interface fixture.

Each scored run covers 6 × 6,000 families. Regimes 0 and 1 use two loci of different diversity, 2 and 3 use three loci with differing noise and gene conversion, 4 mixes three and four loci with balanced biallelic paths, and 5 uses six paths per locus with strong allele sharing. Scoring pools observation numerators and counts. Pooled rows are independent gates. The seven unscored boundary families check 394 rows and 229 locks. Repeated, prefixed and sandwiched probes use the public 1e-12 tolerance.

The two pre-freeze cohorts in cal6000.json and fresh_cal6000.json measured losses against the obsolete table, so their reward fields are not final scores. The second calibration mask was 0x71ad19. freeze.py divided each two-cohort mean by 0.805 and rounded to four decimals. The validation mask `{seed}` was drawn after the freeze. The only validation change in the disposable test copy was the XOR on each regime seed. Four fresh containers gave matching metrics within each seed set at reported precision.

| Run | Reward | Checks | Elapsed s | Slowest mapper s | Headroom range |
|---|---:|---:|---:|---:|---:|
"""
for n in oracle:
 d=read(n)
 r+=f"| {n} | 1.0 | 72/72 | {elapsed(d):.3f} | {max_run(d):.3f} | {min(hr(d)):.2f}–{max(hr(d)):.2f}% |\n"
r+=f"""
The worst overall factor is {total:.2f}× using the 580 s internal cap. The worst regime factor is {single:.2f}× using the 150 s mapper limit. All 84 development and validation cells are within {bounds[0]}–{bounds[1]}% using 100 × (1 − error / ceiling).

### Headroom by scope

Each pair is development / held-out, in percent. The corresponding absolute errors, limits, inventory residuals, row counts and individual timings are in r2/dev.json and r2/fresh.json.

| Scope | Location | Path | Exhaustion | Junction | Transmission | Dosage |
|---|---:|---:|---:|---:|---:|---:|
"""
for k in limits:
 r+='| '+k+' | '+' | '.join(' / '.join(f"{read(n)['headroom_pct'][k][m]:.2f}" for n in ['dev','fresh']) for m in axes)+' |\n'
r+="""
## Adversarial controls

The archived source sizes agree with trial 4wGW5HL. Replaying the recovered files under the archived tests scored 1.0 on 66/66. The exact same files passed Round 2 source integration and ran all six regimes. They missed every accuracy limit independently of the inventory and stress failures.

| Run | Reward | Checks passed | Regimes missing accuracy | Pooled axes missed | Seconds |
|---|---:|---:|---:|---:|---:|
"""
for n in controls:
 d=read(n)
 r+=f"| {n} | {d['reward']} | {d['counts']['pass']}/{d['counts']['total']} | {failed(d) if d['metrics'] else '—'} | {errs(d,'pooled') if d['metrics'] else '—'} | {elapsed(d):.3f} |\n"
r+="""
| Run | Location | Path | Exhaustion | Junction | Transmission | Dosage |
|---|---:|---:|---:|---:|---:|---:|
"""
for n in ['dev','fresh']+controls:
 if read(n)['metrics']: r+=f"| {n} | {pooled(read(n))} |\n"
r+="""
* The strong baseline keeps finite depletion, sequence likelihoods, ordered switches and full trio coupling. It approximates the next retained molecule by the latest fresh draw. It passed all physical and integration checks and failed on accuracy alone.
* The static-reservoir baseline keeps terminal carry and full family inference but resamples from undepleted dosage. It can reuse a spent template.
* The standalone control builds and smoke-tests a working oracle binary in a separate source tree. Source staging properly ignores it. The nop runs smoke on the untouched starter. Both fail at the two required source changes.
* The extra ungapped control retains the serial resolver and the Gaussian and start weighting. It sets the sequence model's instrument gap rate to zero.
* All receipts are in r2 under the run names. r2/controls.py regenerates the two inference controls. r2/replay.sh rechecks the archive. r2/run.sh accepts run names and needs FRESH_SEED for validation runs. r2/audit.sh runs the enumeration and coverage sample. Rebuild the tagged image from the task environment before replay. The earlier B and C reports describe Round 1.

## Handoff

The contract and grader agree on all 42 ceilings. The 20-file PUBLIC-HANDOFF manifest covers the entire public build, instructions and metadata. r2/handoff.py checks fixed source bytes, prefixes, starter hashes, table values and anonymity. Role B should independently verify the serial transition, copy conservation, solver discrimination and resource margins on this round.
"""
(a/'A-REPORT.md').write_text(r)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
