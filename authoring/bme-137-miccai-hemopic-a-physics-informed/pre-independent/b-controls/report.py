from pathlib import Path
from json import loads
import os
os.chdir(Path(__file__).resolve().parent)
def load(name):
    return loads(Path(name,'logs/results.json').read_text())
def axes(name):
    return {(c['family'],c['name']):c for c in load(name)['cases'] if 'error' in c}
strong=axes('strong')
probe=axes('repair-probe')
orig=axes('diagnostic')|axes('remaining')
assert len(probe)==len(strong)==78 and len(orig)==66
failed=[k for k,c in strong.items() if not c['pass']]
print('''# Role B independent verification

**Needs Role A repair.** The submitted oracle failed the original volume bound and cannot fit a zero initial discharge. The shipped solution and public contract are unchanged.

## Public review and freeze

All 11 public SHA-256 values matched the handoff. No paper identifiers, personal names, source links, host paths or mirrors were found. The institutional MIT notice remains. The authorized physics-robotics arm64 image inherits root. This CPU task retains regional fitting, pressure relaxation and tracer storage. After freezing I checked the local upstream checkout at commit 771c25bea63457ec9bb53e37e1c31a7c3f157e16 and its scalar discharge and tracer routines against the batched model conventions.

I moved the prior verifier aside unread and wrote the replacement from the public materials. The freeze manifest is in `b-controls/frozen.sha256`. The original tests are preserved under `b-controls/original-tests`. No previous-round winner was identified.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Verifier seconds | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 0.0 | 4 | 2 | 4.958193 | 0 |
| nop | 0.0 | 0 | 1 | 0.809890 | 0 |

The 600 s budget exceeds four times the early oracle exit. Full native timing and oracle headroom remain uncertified. The private probe took approximately 127.66 s from results file creation to final write (four times this duration is 510.64 s). Both trials ran in the main Docker container. The job artifacts are under `synth/b-verify-jobs` with the task ID and agent suffix. Rerun `bash "$a/b-controls/native.sh"` from the repository root with a set to the task authoring directory. This replaces both job directories.

## Reproducible failures

Indices for strips, regions and batches start at zero. Regime numbers start at one. Run `bash witness.sh` in `b-controls` after building the image as described below. See `witness.log`.

| Witness | Truth | Oracle | Strong | Contract |
|---|---:|---:|---:|---|
| Regime 1 batch 0 strip 16 region 3, V | 11.912313975178105 | 13.853453318610004 | 13.0 | 0.18 through 13 |
| Regime 1 batch 0, volumes above 13 | 0 | 2 | 0 | 0 |
| Regime 6, failed batches | 0 | 5 | 0 | 0 |

1. Use `generate(0,0)` in `tests/phantom.py`. The seed components are 137, 73149, 0, 0. The prior-weighted conversion in `solution/fit.py` returns an unconstrained V from the fitted transit time and F. Batch 3 also fails. Enforce all seven output bounds during conversion, preferably preserving the fitted V/F where feasible.
2. Use `generate(5,0)` with reset [0, 3, 2.3]. The third reset differs from the first and the response denominator is positive. At frame zero the oracle divides by g = 0 in its drive and sensitivity calculations. Nonfinite estimates eventually cause a broadcasting exception in the tracer routine. Apply the 0.02 floor in the fitted dynamics and use the corresponding derivative where the floor is active.

## Workload and scoring

The full suite has 139 checks. Source integrity contributes one, each regime contributes five batch checks and six error limits, and the pool contributes six limits. Every check is mandatory. A failed batch stops grading after its regime. The contract gives each region, batch and regime equal weight at its respective level. Passage uses the time-dependent arterial weights. No additional scoring weights were introduced.

Each of 60 independently seeded phantoms has 36 strips, 32 regions and 60 frames, with two observed runs and one pressure challenge. The generator varies pulse shape, recirculation, late vessel returns, hypoperfusion, collateral delays, vascular fraction, mixing, drift, coherent motion and missing frames. These acquisition settings are independent choices within the published family. Width is the center of a jittered interval. Neighbor is the mean single-side mixing coefficient before edge correction. Motion is the nominal fraction of affected frames during passage.

| Regime | dt | Width | Recirc. | Noise | Neighbor | Drop | Motion | h center | Initial ratios | tau range | Lesion size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|''')
import ast
source=Path('diagnostic/tests/phantom.py').read_text()
settings=ast.literal_eval(source.split('settings=')[1].split('def replay')[0].strip())
for i,row in enumerate(settings,1):
    print('|',i,'|',' | '.join(map(str,row[:8])),'|',row[8:11],'|',row[11:13],'|',row[13],'|')
print('''
The grader hashes the two submitted sources against the starter and verifies all three fixed files. Each batch runs in a fresh isolated Python interpreter with a distinct unprivileged UID and a new output directory. It checks function execution, input preservation, array shapes, dtypes, finiteness, normalization, bounds, all state and map values against independent replay and the central-volume identity. The parent reads fixed-length binary arrays. Missing samples and uncensored priors are valid inputs. The contract specifies no handling for malformed acquisitions, so malformed submissions and outputs are rejected without adding invalid input cases. The monitor samples combined resident memory of the grader and workers against 3 GiB. It cannot guarantee detection of transient peaks or deliberate sandbox evasion. GPU checks do not apply.

## Controls

Build from the task directory with `docker build -t bmebench-b-bme-137-miccai-hemopic-a-physics-informed:verify environment`. From `b-controls` run `bash run.sh nop standalone-bypass naive strong` and `bash probe.sh`. Manual runs use offline disposable containers.

| Control | Passed | Failed | Reward |
|---|---:|---:|---:|''')
for name in ['nop','standalone-bypass','naive','strong','repair-probe']:
    c=load(name)['counts']
    print('|',name,'|',c['pass'],'|',c['fail'],'|',Path(name,'logs/reward.txt').read_text().strip(),'|')
print('''
The starter fails the change check. The standalone program produces independent surrogate maps but lacks the two integration hooks. The static control uses median vessels, clipped priors and constant relaxation, amplitude and vascular fraction. The strong solver fits gamma pulses after robust row rejection, fills dropouts, inverts the moving spatial mixture by Jacobi iteration, and jointly fits two runs with robust damped Gauss–Newton, finite differences, drift terms and Gaussian priors. It combines flow and volume priors in log space and enforces all bounds.
''')
print('Strong solver missed',len(failed),'limits across',len(set(k[0] for k in failed)),'groups.',', '.join(' '.join(k) for k in failed))
print('''
## Numerical comparison

The official oracle has no valid pooled score. The raw column comes from private diagnostic replays with the output-bound rejection changed to logging. These numbers are descriptive only. Run `bash replay.sh` for these diagnostics. The first replay reaches regime 6 and the second resumes at regime 7. A dash means the oracle produced no score. The private probe applies a discharge floor and clips the seven outputs using `probe.sh`, then runs the unmodified frozen tests. Its headroom is 100 × (limit − error) / limit. All decisions use unrounded values. Full batch records are in the respective control logs.

| Group | Axis | Raw oracle | Strong | Ceiling | Repair probe | Probe headroom |
|---|---|---:|---:|---:|---:|---:|''')
margins=[]
for k,c in probe.items():
    val=c['error']
    lim=c['limit']
    margin=100*(1-val/lim)
    margins.append((margin,k))
    print('',*k,orig[k]['error'] if k in orig else '—',strong[k]['error'],lim,val,f'{margin:.2f}%','',sep=' | ')
print()
print('Minimum probe headroom was %.2f%% on %s %s.'%(min(margins)[0],*min(margins)[1]))
