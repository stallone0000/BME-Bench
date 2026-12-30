"""Render the restricted report and status only after verifying the archived receipts."""
from verify import *
lines=[]
def say(s=''): lines.append(s)
def row(*cells): say('| '+' | '.join(map(str,cells))+' |')
def table(*labels):
    row(*labels)
    row('---',*['---:']*(len(labels)-1))
def pretty(k): return k.replace('_',' ').capitalize()
def pool(label):
    x=read(label)['metrics']['pooled']
    return [f'{x[k]:.8f}' for k in axes]
def violations(label): return sum(map(len,failed(read(label)).values()))
def regimes(label,n=1): return sum(len(v)>=n for k,v in failed(read(label)).items() if k!='pooled')
say('''# Round 2 repair verification

**Ready for Role B.** The original independent verifier now passes 50/50. The expanded verifier passes 78/78 in native Harbor 0.28.0 and in two Docker runs on each of the development and held-out suites. The original and expanded suites have separate receipts.

## Failure and repair

The old program aborted on the supplied reciprocal translocation at call 524. The two possible library orders shared a dense table of 4,194,304 states, above its 4,000,000-entry rejection threshold. The exact input is in repair/relay524.in. The archived source reproduced the exception and signal 6 in Docker.

The repaired model shares path profiles and the inventory of exact probe matches. For each library order it intersects the supported histories across shared probes until stable. An order with no feasible joint assignment contributes zero mass. Each connected component contributes a log normalizer. Window log likelihoods use the same zero-signal reference in both orders, including when a window becomes constant after pruning. The oracle weights each conditional posterior by its evidence times the original order prior. It returns probabilities in the original, unpruned history order.

Before forming a window table or dense elimination workspace, the solver estimates storage. Over-budget branches enumerate the supported histories of a path, release the large tables, solve disjoint subproblems, and add their evidence. The fallback is exact. Runtime can still grow exponentially for arbitrary densely connected graphs outside the sampled layouts.

The Docker audit in repair/audit.log checks the old failure, the public smoke example, exhaustive enumeration on a two-pool genome and both execution modes on call 524. The 192 feasible joint assignments agree to 3.34e−16. Across all 12 rows of the counterexample the largest absolute difference from the independent solver was 3.11e−14 in the standard build and 3.01e−14 with the table budget reduced to 64 KiB to force splitting. The unchanged Role B verifier in r2-before-repair/tests ran in 33.322 seconds. All 35 losses match the archived independent results to seven decimal places, including the full 9,000-call relay panel and its repeat.

## Physical computation and limits

This task runs on two CPUs without a GPU on the authorized ARM64 image. The raw joins are local to main.cpp. The pinned C++ path engine constructs oriented alternating interval and junction walks before infer receives the genome. Short circles retain their closing edge. The verifier compares the driver and header byte for byte. The solver propagates reversed copies, fold capture and healing along the retained derivative, models single-unit circles and fused linear acentrics, and integrates homolog-specific base overlap in each measurement window. The marker counts tie those histories to reciprocal copies and a single shared order across the noisy early and late assays. PROVENANCE.md maps the paper and pinned implementation and identifies synthetic extensions.

## Calibration and independent validation

The six original panel generators retain their initial seeds and all original scored calls. Four additional regimes stress successive proximal ruptures, poorly resolved depth on aligned homologs, near-independent late phase on circular derivatives, and low late precision on mixed derivatives. Preliminary 9,000-call pilots showed greater seed variation on several panels. Four panels now have 18,000 calls and homolog cancellation has 27,000. Five panels retain 9,000 each. The ten panels have equal weight for the pooled limits. There are 144,000 scored calls, ten unscored boundary calls and a byte-identical relay repeat.

The independent implementation in b-controls/r2/ref_exact_genome.cpp provided two calibration runs at the final sample sizes. freeze.py uses the mean of their losses divided by 0.805, rounded to eight decimal places. Calibration receipts sizing and pilot2 use provisional limits and serve only as measurements. The new contract and grader have identical inclusive ceilings. The frozen file digests precede the single fresh seed drawn in repair/fresh.seed. Only the seed prefix differs on validation. The oracle agrees with the independent development losses within 1e−10 on all 55 cells.

Each entry is development / held-out headroom in percent, computed as 100 × (1 − loss / ceiling).''')
say()
table('Scope','Bridge','Linear','Circle','Phase pair','Dosage')
m=[margins(read(k)) for k in ('dev1','fresh1')]
for name in read('dev1')['metrics']:
    row(pretty(name),*[' / '.join(f'{marg[name,k]:.2f}' for marg in m) for k in axes])
say()
table('Docker run','Reward','Checks','Verifier seconds','Longest panel seconds','Peak MiB')
for name in oracle:
    wall,peak=runtime(name)
    row(name,'1.0','78/78',f'{wall:.3f}',max(read(name)['timings_sec'].values()),f'{peak/2**20:.1f}')
say()
say(f'''The 23 discrete checks cover output and conservation for every panel and the byte-identical repeat. All passed in each oracle run. Repeated runs have identical reported losses. The Docker runs used a 3 GiB container cap, 2 GiB candidate address space, two CPUs, four thread caps of two, automatic removal and no network. The minimum margin across per-panel and total verifier times was {min(factors):.2f}×. Native Harbor returned 1.0 for oracle and 0.0 for nop with no exceptions. The oracle verification phase took 56.625 seconds.

## Control results

All controls ran against the final grader. The five numeric columns are the pooled losses. A missing score means the starter emitted no rows.''')
say()
table('Control','Reward','Pass / 78','Over / 55','Bridge','Linear','Circle','Phase pair','Dosage')
for name in ['dev1','fresh1']+ctrl:
    nop=name=='nop'
    row(name,'0.0' if name in ctrl else '1.0',read(name)['counts']['pass'],'—' if nop else violations(name),*(['—']*5 if nop else pool(name)))
say()
say('''The standalone control expands class and site priors without following the arm. The decoupled control evolves each path with other paths held at baseline. The previous winning source is unchanged. The joint MAP control finds a single maximizing complete assignment by max-product with deterministic backtracking. The strong two-stage baseline computes the exact posterior for all noisy libraries, then conditions on every pool together using the path and order marginals from the first stage. This product approximation loses correlations. The order-only MAP control uses the full joint model but chooses the more probable order. All three MAP or two-stage controls passed format, conservation and repeatability.

The entries below identify exceeded ceilings. A dash indicates no exceeded ceiling.''')
say()
strong=['joint_map','strong_competent_baseline','map_order']
table('Scope',*strong)
for name in read('dev1')['metrics']:
    row(pretty(name),*[', '.join(failed(read(k))[name]) or '—' for k in strong])
say()
say('''## Handoff

Run python3 verify.py here to check saved metrics, repeatability, controls, hashes and native receipts. The complete evidence is under repair/. The earlier runs/ directory predates this repair. The public manifest lists all ten public files. The filename and text scan covers the entire task directory. It found no source identity, host, personal account, shared path or mirror identifiers. The graph, driver and shape-only smoke example are unchanged. No symlinks or archives are present inside the task.''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((a/'r2-before-repair/A-STATUS.json').read_text())
margins_all=[v for cells in m for v in cells.values()]
status.update(status='ready_for_b',regimes=10,checks=78,scored_calls_per_suite=144000,continuous_limits=55,
    wrong_controls_failed=len(ctrl),strong_baseline_failed_regimes=regimes('strong_competent_baseline'),
    strong_baseline_multi_axis_regimes=regimes('strong_competent_baseline',2),
    joint_map_multi_axis_regimes=regimes('joint_map',2),control_rewards={k:0.0 for k in ctrl},
    r1_winner_failed_limits=violations('r1_winner'),binding_headroom_pct=[round(min(margins_all),4),round(max(margins_all),4)],
    max_individual_headroom_pct=round(max(margins_all),4),min_runtime_factor=round(min(factors),3),
    evidence='repair/',original_b_checks_passed=50,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,
    held_out_headroom_pct=[round(min(m[1].values()),4),round(max(m[1].values()),4)],
    peak_docker_bytes=max(runtime(k)[1] for k in oracle),repair='ORACLE_OVERSIZE_CLIQUE_ABORT_ON_VALID_TRANSLOCATION')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
