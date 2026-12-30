import re,json,hashlib
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
r=a/'r2-results'
def read(k):
 d=json.loads((r/k/'results.json').read_text())
 assert d['counts']['total']==42
 assert d['reward']==float((r/k/'reward.txt').read_text())
 return d
def detail(k):
 return {x['id']:x['details'] for x in read(k)['cases']}
def sla(k):
 return {x:v for x,v in detail(k).items() if 'value' in v}
def digest(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
def wall(k):
 s=(a/(k+('-r2' if not k.endswith('repeat') else '')+'.log')).read_text()
 m=re.search(r'real\s+(\d+)m([0-9.]+)s',s)
 return int(m[1])*60+float(m[2])
def failures(k):
 return [i for i in range(1,5) if any(x.startswith(f'g{i}_') and v['value']>v['limit'] for x,v in sla(k).items())]
def output(k):
 return detail(k)['scored_execution_and_limits']['output_sha256']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','local_phase']
oracles=['development','development-repeat','validation','validation-repeat']
names=['GErr','GBrier','Path','Cis','Tract','Shift']
groups=['pooled','g1','g2','g3','g4']
keys=[g+'_'+x.lower() for g in groups for x in names]
limits=[float(v) for v in re.findall(r'0\.\d{6}',(t/'environment/CONTRACT.md').read_text().split('| Group |')[1])]
for k in oracles+controls:
 assert read(k)['reward']==int(k in oracles),k
 assert [sla(k)[m]['limit'] for m in keys]==limits,k
 assert detail(k)['scored_execution_and_limits']['line_count']==20000
 assert detail(k)['scored_execution_and_limits']['bad_lines']==0
 assert detail(k)['boundary_invariants_and_replay']['byte_identical']
 assert (r/k/'results.json').is_file()
for k in oracles[:3:2]:
 assert output(k)==output(k+'-repeat') and sla(k)==sla(k+'-repeat')
assert output('validation')!=output('development')
assert output('standalone_bypass')==output('nop')
assert len(failures('strong_competent_baseline'))==4
assert all(sla('r1_winner')[m]['value']>sla('r1_winner')[m]['limit'] for m in keys[:6])
for k in ['r1_winner','strong_competent_baseline','local_phase']:
 assert all(c['status']=='pass' for c in read(k)['cases'] if 'value' not in c['details'])
h=[m['headroom_pct'] for k in oracles for m in sla(k).values()]
assert min(h)>=15 and max(h)<=24
worst=max(read(k)['timings']['scored_run_sec'] for k in oracles)
gross=max(wall(k) for k in oracles)
assert worst<=75 and gross<=150
fresh=int((a/'validation-r2.seed').read_text())
log=[]
add=log.append
add(f"""# Role A Round 2 verification

Task `{a.name}` is a single CPU-only T05_CSB extension in the compbio-gpu ARM64 image. The Round 1 Role B report was read in full before editing. B-REPORT, B-STATUS and the C records still describe the prior round. The previous Role A handoff and controls are preserved in r1-backup. The archived task remains intact.

## Systems change

The graph, global alignment and both graph methods remain in the execution path. Every junction observation is inserted and aligned. The full upstream graph.cpp precedes the marker with one extra newline. The pinned checkout, operator crosswalk and component license are recorded in PROVENANCE.md. The supplied cohorts are simulations, with no claim of clinical validation.

A fixed transmitted allele can disappear from much of child 2's tissue even though it remains germline. A single terminal tract has a retained parent and a growth course shared across three visits. The same event alters depth in two phase bins, the distribution of whole molecules spanning the left boundary, singleton origins on split reads and endpoint tags. The same inherited paths determine retained-allele dosage across these observations. Multiplicities sum to two. Cumulative probabilities of a tract cannot retreat along the chromosome. Signed alternate changes consume both tract mass and the proband's germline heterozygote mass.

The driver preserves both extension signatures. A zero-initialized mosaic field represents a valid no-clone prediction. The 17,626-byte graph prefix and eight build inputs are checked. The direct method probes, contract and two-thread execution budgets are aligned. This is retrospective inference with a resource bound. There is no claim of online causality. The public fixture is one three-site shape check. The public handoff contains only scope and the 16 public file digests.

## Round 1 replay

The recorded heredoc and five subsequent edits from trial FWRx6BD reproduce `a-controls/r1_winner/src/graph.cpp` with SHA-256 `{digest(a/'a-controls/r1_winner/src/graph.cpp')}`. The private replay script operates on the clean archive. `check-recovery-r2` checks byte equality and compares all 20 logged scores to the original Harbor trial. The archived Docker replay earned 1.0 on 32/32 checks. The identical source compiled against Round 2, passed the 12 nonscoring checks and failed every pooled loss including all four inherited axes. See recovery-r2.log and r2-results/recovery.

## Verification and controls

The private verifier adapts the previous C++ simulator, evaluator and Python runner. The scored pass uses 5,000 blocks per acquisition group in shuffled order. G1 stresses deletion dropout, G2 splits and label switching, G3 clipped noisy junctions, G4 unequal family coverage and leakage. All groups include both courses and the no-clone possibility. The 24 replay blocks cover assay and size boundaries. The two new losses score joint course and retained-parent uncertainty along the tract and changes in alternate junction fraction over three visits. The pooled ceilings are tighter than the mean group ceilings. Every limit binds independently for acceptance.

| Implementation | Reward | Checks passed | Groups failed | GErr | GBrier | Path | Cis | Tract | Shift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for k in controls+['development','validation']:
 d=read(k)
 add(f"| {k} | {d['reward']} | {d['counts']['pass']}/42 | {len(failures(k))}/4 | "+' | '.join(f"{sla(k)[m]['value']:.8f}" for m in keys[:6])+' |')
add("""
The strong baseline uses the joint three-visit inference engine, selects the modal whole tract including the null possibility and conditions all predictions on that segmentation. The local-phase control integrates over a shared label at each site across visits and resets it between sites. The decoupled model integrates transmission and founder genotypes using independent site evidence and assumes no clone. The standalone control installs an independent executable and exercises it on smoke input. Clean rebuilding ignores it, yielding the exact nop output digest. Nop leaves both starter methods untouched.

| Control | G1 failed axes | G2 failed axes | G3 failed axes | G4 failed axes |
|---|---|---|---|---|""")
for k in controls:
 cols=[]
 for i in range(1,5):
  cols.append(', '.join(m for m in names if sla(k)[f'g{i}_{m.lower()}']['headroom_pct']<0) or 'None')
 add('| '+k+' | '+' | '.join(cols)+' |')
add(f"""
## Oracle and calibration

The private oracle marginalizes local sequence errors and physical cell sources. A sparse forward pass retains up to 320 founder-history rows with all 16 phase configurations inside each row. Older tract starts merge after three sites. It draws 512 deterministic backward samples and uses them jointly for probabilities and path decisions. Pruning and finite sampling make this an approximation. The unpruned three-site terminal law matched a separate enumeration over founder triples, source assignments, all transmissions, clone hypotheses and phase paths to L1 error 1.65e-14. See check-r2 and audit-dp-r2.log. The independent scoring fixture reproduced a perfect family, analytically computed null-tract losses and six invalid-output rejections. See check-scoring-r2 and score-r2.log.

Calibration used 806475193 and 475639977. The first holdout, 148630536, passed but reached 24.18% on G3 Shift. It was reclassified as calibration. The final limits use all three means divided by 0.82 pooled or 0.805 per group, rounded to six decimals. `freeze-r2.py` and `frozen-r2.sha256` record this lock. Only afterward was the separate validation seed {fresh} drawn. The final validation changed the scored and boundary seeds only. Earlier provisional logs are retained for audit. No oracle changes were made between calibration and validation.

The entries below give loss and percent headroom, computed as 100 times (limit minus loss) divided by limit. The score comparisons use unrounded binary64. All 30 checks on both final seeds fall within {min(h):.2f}% to {max(h):.2f}%.

| Seed and cohort | GErr | GBrier | Path | Cis | Tract | Shift |
|---|---:|---:|---:|---:|---:|---:|""")
for k in ('development','validation'):
 for i,g in enumerate(groups):
  add('| '+k+' '+g+' | '+' | '.join(f"{m['value']:.8f} ({m['headroom_pct']:.2f}%)" for m in [sla(k)[j] for j in keys[6*i:6*i+6]])+' |')
add("""
## Docker replay evidence

| Run | Checks | Caller seconds | Docker wall seconds | Full scored output SHA-256 |
|---|---:|---:|---:|---|""")
for k in oracles:
 add(f"| {k} | 42/42 | {read(k)['timings']['scored_run_sec']:.3f} | {wall(k):.3f} | `{output(k)}` |")
add(f"""
Worst caller time was {worst:.3f} s against 300 s ({300/worst:.2f}×). Worst Docker wall time including installation, compilation, probes and scoring was {gross:.3f} s against 600 s ({600/gross:.2f}×). The verification runs used the required image tag, --rm, two CPUs, four thread caps set to two, network isolation and cleanup traps. The temporary task tag was removed after verification. The upstream base remains available.

Reproduce with `./run-r2 build`, `./run-r2 oracle development`, `./run-r2 oracle validation {fresh}` and `./controls-r2`. Run the private checks with `./check-r2`, `./check-scoring-r2` and `./check-recovery-r2`. Every final result is under r2-results using its row name. The final audited tree is frozen in frozen-r2.sha256. Remove the temporary image after the runs. Role B can work independently from PUBLIC-HANDOFF.md, instruction.md, task.toml and environment only.""")
(a/'A-REPORT.md').write_text('\n'.join(log)+'\n')
status=json.loads((a/'r1-backup/A-STATUS.json').read_text())
status.pop('r0_recovery_reward')
status.update(status='ready_for_b',round=2,wrong_controls_failed=len(controls),r1_recovery_reward=1.0,
 control_rewards={k:read(k)['reward'] for k in controls},oracle_rewards={k:read(k)['reward'] for k in oracles},development_seed=806475193,validation_seed=fresh,scored_blocks=20000,continuous_checks=30,oracle_headroom_pct=[min(h),max(h)],caller_worst_seconds=worst,caller_runtime_margin=round(300/worst,2),verifier_runtime_margin=round(600/gross,2),contract_sha256=digest(t/'environment/CONTRACT.md'),verifier_sha256=digest(t/'tests/verifier.cpp'),task_manifest_sha256=digest(a/'frozen-r2.sha256'),scored_sha256={k:output(k) for k in oracles},image_removed=True)
status['real_system_mechanisms']+=['three-visit mosaic terminal loss of heterozygosity with irreversible segment origin','whole-slot recombinant capture and signed allelic shift conservation']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
