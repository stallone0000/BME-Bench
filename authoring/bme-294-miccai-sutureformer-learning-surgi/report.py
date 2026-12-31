"""Mechanical summary of final Docker runs. Execute in the private authoring directory."""
import ast
import json
import pathlib
import statistics
import re

root = pathlib.Path.cwd()
spec = json.loads((root/'seed_spec.json').read_text())
task = root.parents[1]/'tasks'/spec['task_id']
source = (task/'tests/verify.py').read_text()
limits = [ast.literal_eval(re.search('^'+name+r' = np.array\((.*)\)',source,re.M)[1])
          for name in ['LIMIT','LOCAL']]
names = ['ADE','FD','Velocity','Acceleration','Brier','FDE']
def read(name):
    return (root/(name+'.log')).read_text().splitlines()
def scores(name):
    return json.loads(next(s for s in read(name) if s.startswith('{')))
def seconds(name):
    return float(next(s for s in read(name) if s.startswith('seconds')).split()[1])
def peak(name):
    return int(read(name)[-1])/2**20

runs = ['oracle1','holdout1','oracle2','holdout2']
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
assert all('pass True' in ' '.join(read(r)) for r in runs)
assert all(read(r)[-2]=='0.0' for r in controls)
assert all(scores(r+'1')==scores(r+'2') for r in ['oracle','holdout'])
assert max(map(seconds,runs))<=120 and max(map(peak,runs+controls))<3072

def rows(result):
    return [result['pooled'][:5],list(map(max,zip(*result['local'])))]
def fail(metrics,lim):
    return [n for n,m,l in zip(names,metrics,lim) if m>l]
def ff(name):
    return [fail(row,limits[1]) for row in scores(name)['local']]
kill = sum(len(f)>=2 for f in ff(controls[-1]))
assert kill>=4
for run in runs:
    for vals,lim in zip(rows(scores(run)),limits):
        assert all(.15<=1-v/c<=.24 for v,c in zip(vals,lim))
r = []
def out(*lines):
    r.extend(lines)
out('# Round 0 engineering report','',
    '## Scope and critical path','',
    'The task tests endoscopic forecast inference on a calibrated rotating needle bench. The private source ledger maps sections, equations and files. The clinical videos are unreleased. The simulated trajectories do not establish surgical efficacy. No learned checkpoint or training convergence is required. The target ARM64 image performed all computation on two CPUs with networking disabled and a 3 GiB cgroup limit. No GPU slot or compose override was used.','',
    'Byte comparisons against the pinned checkout matched collate.py, guidance.py, direction_map.py, ade.py, fde.py and frechet.py exactly. The evaluator is a trimmed and instrumented version of the upstream batch rollout. The fixed adapter rasterizes prefix-only confidence and invokes the upstream padded collator. Its evaluator passes observed crops, coordinates and mask to the observation encoder, calls the modified goal generator with a bank of independent demonstration traces and runs the policy autoregressively. The inherited soft compass integration and active masks determine all scored positions. The verifier holds true trajectories outside the model subprocess, checks the integration manifest, independently replays each logit/magnitude trace and evaluates the original keyframe metric functions and expert direction labels. Direct coordinate submission has no entry point. The upstream license travels with the private verifier in tests/NOTICE.','',
    'Every suite has 1152 movies. The 12 parameter rows in tests/phantom.py vary foreshortening, tissue drift, illumination, transient instruments, glints, drive modulation, load dispersion and noise. Within each row stratified random poses and oscillatory deflections cross two observation lengths and two sampling intervals. RGB rendering includes a moving texture, vessel-like strands and an antialiased metal shaft. The shaft and texture have separate reference frames. Ground truth uses continuous geometry, avoiding leakage from future spline knots.','',
    'The reference estimates the tissue frame by robust registration, initializes a conic in that frame, then fits transverse metal intensity profiles and both endpoint responses with a constrained moving projection and timing model. The demonstration bank informs radius and phase. Sparse pins and the current rollout state constrain the forecast. The action head balances directional probability calibration against tracking error and limits changes of velocity. The approach uses a model of the specified bench dynamics, without hidden trial parameters. It replaces offline neural training and retains the paper’s test-time navigation problem.','',
    '## Repeatability and resources','',
    "The early stress draw (1470914097) passed binary grading but had pooled ADE, FD and Brier margins below 15%. It was retired into calibration. The final ceilings reflect those observations, including a tighter local acceleration ceiling. A second draw (1835315853) revealed sensitivity in the worst-regime distance metrics. We doubled the regime size by pairing the two complete 48-movie panels (30741 and 1835315853) in development. The final check uses two further independent panels. Each regime has its own full set of six ceilings.","",
    'Development and independent suites ran twice each using the same image and solver. The independent seed pair was drawn after calibration. It regenerates all cases under the same regime definitions, including texture and demonstration noise. Raw full-precision JSON fields match across repeats for each seed. Timings are in-process verifier wall times, including worker startup and excluding Docker startup and initial verifier imports. Memory is the container cgroup peak, including the model and verifier.','',
    '| Log | Seed | Result | Seconds | Peak MiB | Timeout multiple |',
    '|---|---:|---:|---:|---:|---:|')
for run in runs:
    out(f"| {run} | {scores(run)['seed']} | pass | {seconds(run):.3f} | {peak(run):.2f} | {600/seconds(run):.1f}× |")
out('','## Error budgets','',
    'Headroom is 100 × (ceiling − observed) / ceiling. The regime statistic is the largest regime mean separately for each metric. Pooled limits bind across the complete suite. The local checks prevent a trade of severe failures against easy cases.','',
    '| Check | Limit | Dev | Margin | Independent | Margin |',
    '|---|---:|---:|---:|---:|---:|')
for i,lim in enumerate(limits):
    for n,l,a,b in zip(names,lim,rows(scores(runs[0]))[i],rows(scores(runs[1]))[i]):
        out(f"| {['Pooled','Worst regime'][i]} {n} | {l:.3f} | {a:.6f} | {100*(1-a/l):.2f}% | {b:.6f} | {100*(1-b/l):.2f}% |")
        print(i,n,round(100*(1-a/l),2),round(100*(1-b/l),2))
out('','| Hard check | Required | Dev and independent |','|---|---|---|',
    '| Files and entry points | Both edits and every fixed digest | Pass |',
    '| Outputs | Finite, guidance in [0,1], magnitude in [0,0.05] | Pass |',
    '| Replay | ≤0.001 pixel/component | Pass |',
    '| Travel and acceleration | ≤13 px/frame and ≤8 px/frame² | Pass |',
    '| Regimes accepted | 12/12 | 12/12 |','',
    '## Wrong controls','',
    'The unchanged starter and a separate demonstration-based harmonic forecast both fail integration. The static control extrapolates the recent least-squares velocity through the compass decoder. The strong solver uses robust tissue registration, iterative trimmed ellipse initialization, joint soft-L1 fitting of shaft points, pins, projected pose, harmonic translation and rate, radius and speed priors, last-pin correction, and the same calibrated action head as the reference. Its failure is quantitative. Both numerical controls complete the full trace checks.','',
    '| Control | Reward | ADE | FD | Velocity | Acceleration | Brier | FDE | Failed regimes |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for name in controls:
    if name in controls[:2]:
        out(f'| {name} | 0.0 | — | — | — | — | — | — | integration |')
    else:
        row = ' | '.join(f'{x:.6f}' for x in scores(name)['pooled'])
        out(f'| {name} | 0.0 | {row} | {sum(bool(f) for f in ff(name))}/12 |')
out('',f'Strong solver exceeded at least two local limits in {kill} regimes. Regime numbering matches the zero-based verifier output.','',
    '| Regime | Strong solver local violations |','|---|---|')
for j,f in enumerate(ff(controls[-1])):
    out(f"| {j} | {', '.join(f) or 'none'} |")
out('','Both starter and solved smoke checks passed. Harbor parsed the configuration and resolved the task locally. Tests were run with Docker, without a full Harbor agent trial. The controls provide discrimination evidence. A blind frontier-agent pass rate has not been measured. Rebuild with the specified dev tag before rerunning the private run script. Use the first argument oracle or a control directory name and optionally the comma-separated seed pair as the second argument. Full unrounded values are in the corresponding logs.')
(root/'A-REPORT.md').write_text('\n'.join(r)+'\n')
status = dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],
              gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],
              real_system_mechanisms=['Moving endoscope tissue registration','Projected curved-needle tracking with load and oscillation','Demonstration-conditioned masked soft compass rollout','Keyframe trajectory and dense action evaluation'],
              wrong_controls_failed=4,strong_baseline_failed_regimes=kill)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
