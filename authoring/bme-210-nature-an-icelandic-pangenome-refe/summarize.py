from pathlib import Path
import re,json,ast
here=Path(__file__).resolve().parent
t=here.parents[1]/'tasks'/here.name
root=here/'verified'
seed=json.loads((here/'seed_spec.json').read_text())
def matrix(key):
 text=(t/'tests/grade.py').read_text().split(key+'=np.array(')[1].split(')')[0]
 return ast.literal_eval(text)
caps=matrix('CAPS')
limits=matrix('LIMITS')
tiers=ast.literal_eval((t/'tests/grade.py').read_text().split('GROUP=')[1].splitlines()[0])
names=['Location','Path','Minor path','Transmission','Dosage']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
oracles=['dev1','dev2','fresh1','fresh2']
logs={run:(root/(run+'.log')).read_text() for run in controls+oracles}
def field(run,key):
 return re.search('^'+key+r'\s+(\S+)',logs[run],re.M)[1]
def results(run):
 rows=[list(map(float,s.split()[1:6])) for s in logs[run].splitlines() if s.startswith('pool ') or s[0:1].isdigit()]
 assert len(rows)==13
 return rows
def violations(row,limit):
 return [n for n,v,b in zip(names,row,limit) if v>b]
def margins(row,limit):
 return [100*(1-v/b) for v,b in zip(row,limit)]
def elapsed(run):
 m,s=field(run,'real').rstrip('s').split('m')
 return int(m)*60+float(s)
def tab(*args):
 print('| '+' | '.join(str(x) for x in args)+' |')
def header(*args):
 tab(*args)
 tab(*['---']*len(args))

for run in oracles+controls:
 assert field(run,'reward')==('1.0' if run in oracles else '0.0')
 if run in controls[:2]:
  assert 'Interface OK' in logs[run] and 'extend both kernel' in logs[run]
  continue
 rows=results(run)
 if run in oracles:
  assert not violations(rows[-1],limits)
  assert all(not violations(row,caps[g]) for row,g in zip(rows,tiers))
for a,b in (oracles[:2],oracles[2:]):
 assert results(a)==results(b) and field(a,'sha256')==field(b,'sha256')
assert field('dev1','sha256')!=field('fresh1','sha256')
print('''# Role A validation

## What runs

The benchmark asks for probabilistic paired-end mapping and haplotype transmission in simulated duplicated human-like intervals. A run contains 5,400 independent trios, 17,100 locus-trios and 854,550 paired fragments. The panel includes locally phased substitutions, short tandem insertions and deletions. Complete sequences can recur at different loci. True chromosome draws, fragment origins, transmission and all three diploid dosages are recorded before sequencing. Each regime has its own library, panel and coverage settings. No patient sequences, clinical decisions or model weights are involved.

The fixed C++ driver indexes every spelled path through the pinned rolling minimizer kernel in sketch.cpp and sketch_cache.cpp. For each read it calls the same code, including final flush and location decoding. The reverse mate uses get_reverse_complement from sequence_utils.cpp. Votes supply clipped windows to the candidate scoring extension. The driver calls log_sum from alignment_utils.cpp and passes normalized evidence to the family extension in that module. The extensions have no direct access to the hidden truth or complete reference. The private provenance record maps the kernels to the paper.

A separate gcov run (coverage.sh, verified/coverage.txt) processed 18 panel paths and 135 read pairs. It counted 288 sketch cache initializations, 32,657 rolling-buffer writes, 288 last-sketch emissions, 135 mate reversals, 21,600 Phred conversions and 270 double log-sum evaluations in the retained kernels. This instrumentation was outside the timed builds.

The verifier stages only the named source files and compiles in a fresh directory. It checks every immutable file against SHA-256, preserves both utility prefixes and requires both extensions to change. A working external executable with the starter sources intact therefore cannot meet the integration gate. A header-only template injection or hostile execution is outside the allowed submission model. The source checks do not establish a security sandbox.

## Reference and comparison

The reference scores quality-dependent base observations and sums ungapped and single-gap alignments on both sides of the seeded diagonal. It handles clipped windows by excluding placements that cross the boundary. Insert density and path length weight the two ends together. This is a local approximation with a small evidence floor, so missing seeds or competing diagonals can still cause errors. The second stage evaluates unordered diploid configurations jointly across loci, then indexes them by ordered transmitted and remaining chromosomes. It marginalizes each parent's remaining chromosome before joining the transmitted chromosomes with the child's likelihood. The resulting posterior supplies both chromosome marginals and fragment assignments. The small independent audit in audit.cpp enumerated all 256 ordered assignments on a two-locus example, with agreement within 1e-9 and a separate boundary mismatch check. audit_grader.py independently checked hand-computed losses for perfect and perturbed predictions, rejection of invalid probabilities and missing rows, deterministic simulation and agreement of each true path with the source member.

The first pilot used panels without deliberate whole-allele sharing. Per-locus updates almost equaled joint inference there. The final task uses gene-conversion-like sequence sharing so that other loci can explain the same material. Calibration runs with 300 families exposed variability in worst-regime inheritance errors. Final suites use 450 per regime and two sets of worst-case limits. Family generation, measurement and reference implementation are identical between final suites. The second suite changes only the root seed. Earlier calibration runs were excluded from these results. The development data fixed the reference scale. Two additional calibration seeds exposed variability in the maximum transmission loss, so its local ceilings were recalibrated before the final unseen run. The last independent root seed was held out from those decisions. The calibration directory preserves the exploratory history.

## Quantitative gates

All five errors are lower-is-better. Headroom is 100 × (limit − measured) / limit. A worst margin is the minimum margin for that metric across all twelve individual regimes, with each regime using its published limits. Local limits prevent sacrificing a difficult library. Easier regimes can have larger individual margins.
''')
header('Metric','Pooled limit','Dev','Margin','Fresh','Margin','Worst dev margin','Worst fresh margin')
for j,name in enumerate(names):
 vals=[]
 worst=[]
 for r in ('dev1','fresh1'):
  rows=results(r)
  vals.extend([f'{rows[-1][j]:.9f}', f'{margins(rows[-1],limits)[j]:.2f}%'])
  worst.append(f'{min(margins(row,caps[g])[j] for row,g in zip(rows,tiers)):.2f}%')
 tab(name,limits[j],*vals,*worst)
print('''
All reference runs passed the two source gates and all row, width, finiteness, probability range and mass checks. There were zero malformed outputs. Each family contributes one row per pair and four chromosome rows. Each chromosome row is normalized per locus. A discrete gate is exact except for the published mass tolerance of 1e-6. Results are binary.
''')
print('## Negative controls\n')
header('Control','Reward',*names,'Regimes over any limit')
for r in controls:
 if r in controls[:2]:
  tab(r,field(r,'reward'),*['—']*5,'Source gate')
 else:
  rows=results(r)
  tab(r,field(r,'reward'),*['%.9f'%v for v in rows[-1]], sum(bool(violations(v,caps[g])) for v,g in zip(rows,tiers)))
print('''
The untouched starter and external reference binary both passed the interface smoke. Both were rejected before data evaluation. The static control uses the same quality and gap extension as the oracle, independent frequency-weighted pair calls and parent/child read support for chromosome estimates. The strong control also uses the oracle sequence stage. It combines two initial distributions with two sweep orders for four fits, each with 15 alternating iterations of local full-trio posterior updates, damping, frequency regularization and averaging. Every update integrates transmitted and remaining haplotypes at one locus, modeling the other loci by expected source density. That approximation loses dependence between competing explanations of identical sequences.
''')
header('Regime',*names,'Strong control exceeded')
miss=both=0
for i,(row,g) in enumerate(zip(results(controls[-1]),tiers)):
 bad=violations(row,caps[g])
 miss+=bool(bad)
 both+=len(bad)>=2
 tab(i,*['%.7f'%v for v in row],', '.join(bad) or 'None')
assert both>=4 and len(violations(results(controls[-1])[-1],limits))>=2
print(f'\nThe strong control missed {miss} regimes, including {both} on at least two axes. These controls measure specific numerical approaches. No frontier model trial was performed.\n')
print('## Determinism and resource audit\n')
print('Docker used the authorized ARM64 image with CPU-only execution, two CPUs, all four thread variables at two, network disabled, a 3 GiB memory cap and automatic removal. The validation command is recorded in run.sh. Development uses seed 574980619 and the disjoint stress suite uses 652981417. The verifier runs in the main container. The private verified directory holds the per-run measurements. Times include the compiler, generation, inference, output checks and scoring. Peak memory is from the container cgroup.\n')
header('Run','Reward','Seconds','Peak MiB','Output SHA-256')
for r in oracles:
 tab(r,field(r,'reward'),elapsed(r),round(int(field(r,'peak'))/2**20,2),field(r,'sha256'))
worst=max(map(elapsed,oracles))
assert worst<120
print(f'\nThe 600 s verifier allowance is {600/worst:.2f} times the slowest measured run. This validation used direct Docker runs with the task scripts. It did not run a Harbor agent session.\n')
print('## Reproduction\n')
print('Build the environment directory as bmebench-a-bme-210-nature-an-icelandic-pangenome-refe:dev using the authorized base. Run bash run.sh nop standalone_bypass decoupled_or_static strong_competent_baseline dev1 dev2 fresh1 fresh2 from this directory. The script uses a new container per entry. Run python3 handoff.py to regenerate the public checksums and python3 summarize.py to check the results and print the report. For the independent small test, run bash local.sh, compile audit.cpp with -Ilocal and local/sequence_utils.cpp and local/alignment_utils.cpp using C++17, then execute the resulting test binary.\n')
print('## Reference per-regime results\n')
for r in ('dev1','fresh1'):
 header(r,*names)
 for i,row in enumerate(results(r)[:-1]): tab(i,*['%.7f'%v for v in row])
 print()
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Canonical minimizer mapping of phased path spellings','Quality-aware gapped paired-end alignment','Variation-aware family mapping and diploid transmission inference'],wrong_controls_failed=4,strong_baseline_failed_regimes=miss,strong_baseline_multi_axis_failed_regimes=both)
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
