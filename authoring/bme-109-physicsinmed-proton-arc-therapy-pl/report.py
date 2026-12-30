from pathlib import Path
from statistics import mean
import ast, json, re, hashlib
seed=json.load(open('seed_spec.json'))
task=Path('../../tasks')/seed['task_id']
budget=ast.literal_eval((task/'tests/phantom.py').read_text().split('BUDGET = ')[1])
files=['nop','standalone_bypass','decoupled_or_static','strong','oracle1','oracle2']
logs={name:Path(name+'.log').read_text() for name in files}
results={name:[json.loads(line) for line in txt.splitlines() if line.startswith('{')] for name,txt in logs.items()}
refs=results['oracle1']
assert len(refs)==12 and refs==results['oracle2'] and all(c['ok'] for c in refs)
assert all('reward '+('1.0' if name.startswith('oracle') else '0.0') in logs[name] for name in files)
assert all(len(results[name])==12 for name in files[2:])
def pooled(name):
    return [mean(c['ratios'][i] for c in results[name]) for i in range(4)]
def peaks(name):
    return int(re.search('peak ([0-9]+)',logs[name])[1])/2**20
def elapsed(name):
    return float(re.search('elapsed ([.0-9]+)',logs[name])[1])
def fails(c):
    return [j for j,r in enumerate(c['ratios']) if r>1]
strong=results['strong']
bad=sum(not c['ok'] for c in strong)
multi=sum(len(fails(c))>=2 for c in strong)
both=sum({0,2}<=set(fails(c)) for c in strong)
assert multi>=4 and both>=4 and sum(z>.97 for z in pooled('strong'))>=2
assert max(map(peaks,files))<3072 and max(map(elapsed,files[-2:]))<=120
lines=[]
add=lines.append
add("""# Round 0 engineering report

## Scope and execution path

T10_TDST, CPU only. The task combines the paper's sector and energy pre-selection problem with the same dynamic timing engine the paper uses for evaluation. The prefetched repository supplies the latter. See PROVENANCE.md for the exact boundary. The added respiratory replay, range correction slew and thresholds are benchmark design choices. All coverage numbers are geometric surrogates on synthetic fields. No treatment plans, patient data, clinical dose predictions or commercial planning software are involved.

The hidden generator intersects half rays with ellipsoidal body, tissue and organ surfaces. It samples 192 corresponding material points of a lobulated moving 3D target at eight phases. Three perturbed depth fields share the traversal penalty maps. Cases 0–3 have compact cranial targets, different shielding sectors and heterogeneous inserts. Cases 4–7 have long central thoracic targets between low-density regions. Cases 8–11 have eccentric pulmonary targets and restricted arcs. Rotation, phase, switch latency, acceleration, jerk, aperture width and workload vary across the suite. The material points are a quadrature for the target. The generator uses an analytic approximation for lung density and tumor replacement.

The verifier hashes and loads the upstream motion prefix in its own process. Each selected layer runs through the original State lattice and fastest search with real offline Ruckig boundary-value solves. It separately replays the submitted velocity indices through the upstream segment operator. The resulting clock selects phase-specific WET and organ intersections. The geometry therefore changes achievable speed, respiratory phase and all subsequent target scores. No reported performance values are accepted. Only the extension in trajectory.py is called. An unchanged module raises at that entry. A separate process returns a bounded JSON certificate for each case. This is ordinary same-container Harbor verification, with no claim of isolation from hostile root actions.

The reference computes sparse cached transition matrices with the upstream segment operator. Its compiled search uses exact velocity dynamic programming, sector mutations and crossover, incremental scenario losses, coordinate repair, and annealing that propagates shifts across active slew constraints. Fixed search counts and RNG seeds replace timing-based stopping. The reference optimizes a fixed physical tradeoff with a weak coverage barrier, independently of the four case ceilings. It certifies the chosen geometry's minimum duration. No global optimality claim is made for geometry or range selection.

## Calibration

The preliminary unrestricted correction experiment left the strong control under all pooled ceilings. The final design adds a 1 mm adjacent correction slew limit within each sector, including explicit checks in both solvers and the grader. The reference was rebalanced for hot coverage and retested. The four raw case ceilings are 1.22 times a calibration run rounded to four significant digits. Minimum coverage floors use the measured minimum divided by 1.20 with the same rounding. These limits are provided to every solver. Each pooled ratio has a separate 0.97 ceiling, so a suite of marginal case passes can fail. The calibration cases and grading cases coincide. These are engineered challenge margins, not an estimate of out-of-sample performance.

Headroom below a ceiling is measured relative to the ceiling. The alternate convention relative to reference is also reported. The peak ratio is the largest over all 12 cases.

| Loss | Mean ratio | Pooled headroom | Relative to reference | Peak ratio | Tightest case headroom | Relative to reference |
|---|---:|---:|---:|---:|---:|---:|""")
for i,key in enumerate(['Cold','Hot','Organ crossing','Excess time']):
    avg=pooled('oracle1')[i]
    high=max(c['ratios'][i] for c in refs)
    vals=[1-avg/.97,.97/avg-1,1-high,1/high-1]
    assert all(.15<=v<=.24 for v in vals)
    add(f'| {key} | {avg:.8f} | {vals[0]:.3%} | {vals[1]:.3%} | {high:.8f} | {vals[2]:.3%} | {vals[3]:.3%} |')
floor=[c['min']/b[0] for c,b in zip(refs,budget)]
add(f"""
The minimum coverage surplus ranges from {min(floor)-1:.3%} to {max(floor)-1:.3%} of the floor. Discrete and equality checks are exact gates. Both runs passed 12/12 for integrated schema, one legal selection per sector, trim bounds and slew, strict descending range and resets, lattice bounds, endpoint rest, finite transfers, centered apertures, switching and agreement with the independent upstream time within 1 microsecond.

## Mechanical controls

All controls live under a-controls. The standalone control implements its own Ruckig path search and risk-based selection, passes an independent interface exercise, and leaves the upstream entry unmodified. The static control uses central windows with approximately nine layers, no range correction and exact upstream timing. The competent control uses the same transfer cache, exact geometry-dependent velocity optimization and full moving-field loss calculations. It optimizes maximum normalized loss plus a weighted sum and floor penalty. It screens 48 geometries per restart, performs eight restarts and 18 sector neighborhoods per restart, warm-starts compatible trims, and refines shortlisted alternatives by constrained coordinate descent.

| Run | Reward | Cases passing | Mean cold | Mean hot | Mean crossing | Mean time | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for name in files:
    count=str(sum(c['ok'] for c in results[name]))+'/12' if results[name] else 'entry failed'
    metrics=' | '.join(f'{v:.8f}' for v in pooled(name)) if results[name] else '— | — | — | —'
    reward=1 if name.startswith('oracle') else 0
    add(f'| {"strong_competent_baseline" if name=="strong" else name} | {reward}.0 | {count} | {metrics} | {peaks(name):.2f} |')
add(f"""
The competent control failed {bad} regimes. Of those, {multi} missed at least two continuous ceilings and {both} missed both cold and crossing. The table shows reference raw values and the strong control ratios, in the same loss order. F indicates a missed hard coverage floor.

| Case | Reference raw losses | Minimum C | Strong ratios | Failed axes |
|---:|---|---:|---|---|""")
for i,(c,b) in enumerate(zip(refs,strong)):
    def fmt(v):return ' / '.join(f'{z:.5f}' for z in v)
    failed=[['cold','hot','crossing','time'][k] for k in fails(b)]
    if b['min']<budget[i][0]:failed.append('F')
    add(f'| {i} | {fmt(c["raw"])} | {c["min"]:.5f} | {fmt(b["ratios"])} | {", ".join(failed) or "pass"} |')
runtime=max(map(elapsed,files[-2:]))
add(f"""
## Reproduction

Built bmebench-a-{seed['task_id']}:dev on ARM64 with the authorized base. Image ID sha256:44b7da66fdf5d848fdf6e729b7849a4ad024196755b24ba38565e70dfa00ecd7. The pip build pins compatible binding and build tooling. Runtime uses Python 3.12, NumPy 2.5.5 and Ruckig 0.12.2. Root UID and in-image public hashes were checked. The reference passed the schema smoke.

From this authoring directory, use `./run` for the reference or `./run strong_competent_baseline` and the other control directory names. The launcher uses fresh automatically removed containers, networking disabled, 2 CPUs and 3 GiB with no extra swap. The reference ran twice consecutively with identical per-case results, including times, raw losses and normalized scores. Verifier times were {elapsed('oracle1'):.3f} s and {elapsed('oracle2'):.3f} s. The slower run has {600/runtime:.2f}× timeout headroom. Cgroup peaks include solution installation and verification. Verifier timing covers case generation, candidate processes and replay, excluding solution installation. See oracle1.log, oracle2.log, strong.log and the three named control logs. The gate uses Docker directly. No live frontier-agent trial was performed.
""")
Path('A-REPORT.md').write_text('\n'.join(lines))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['phase-resolved water-equivalent ray geometry','organ-weighted proton range coverage','slew-constrained energy sector selection','jerk-limited minimum-time gantry scheduling'],wrong_controls_failed=4,strong_baseline_failed_regimes=bad,strong_baseline_multi_axis_failures=multi)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
