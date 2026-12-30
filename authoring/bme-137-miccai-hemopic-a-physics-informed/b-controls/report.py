from pathlib import Path
import json
from datetime import datetime
root=Path(__file__).resolve().parent
names=['oracle','nop','standalone-bypass','naive','strong','previous','invalid','diagnostic']
runs={n:json.loads((root/n/'logs/results.json').read_text()) for n in names}
metrics={n:{c['name']:c for c in d['cases'] if 'limit' in c} for n,d in runs.items()}
def margin(c):return 100*(1-c['value']/c['limit'])
oracle=metrics['oracle']
diag=metrics['diagnostic']
assert len(oracle)==len(diag)==78
worst=min(diag,key=lambda k:margin(diag[k]))
lines=[]
add=lines.append
add(f"""# Role B independent verification

**Needs A repair.** The submitted oracle misses six limits and has less than 15% slack on another six. All pooled scores pass. The largest miss is regime 11 Storage. The independent settings below differ from the earlier calibration. No ceilings or acquisitions changed after the blind freeze.

## Reproduction and tested repair

Run `bash authoring/bme-137-miccai-hemopic-a-physics-informed/b-controls/native.sh` at the repository root to repeat both Harbor jobs. This replaces the two named job directories. The exact generator is in `tests/experiment.py`. For regime 11 call `batch(10,k)` for k from 0 through 4 with NumPy seeds [837191,10,k]. Use 0.8 s sampling, reset ratios [0,4,3], sigma 0.0002, width 0.81–1.19 s, 5% passage motion, 2% dropout and mean vascular fraction 0.16. Average the five batch means of absolute log relaxation error. The five oracle values follow.

""")
add(', '.join(str(c['errors'][2]) for c in sorted(runs['oracle']['cases'],key=lambda c:c['name']) if c['name'].startswith('replay-11.')))
add(f"""

The first four pointwise iterations scale residuals by 3.6 × sigma × scale. Small sigma can suppress information while the parameter estimates are still far from the observations. In a private copy I replaced only `3.6*sd*scale` with `3.6*max(sd,.001)*scale` in that weight. The later motion fit and regularization still use measured sigma. This diagnostic passed 138/138 with minimum headroom {margin(diag[worst]):.5f}% on {worst}. Role A can reproduce it with the diagnostic control. The shipped solution is unchanged. Verify any repair again in native Harbor.

## Verification design

All 11 handoff checksums matched. I found no prohibited identity or local infrastructure strings. The institutional MIT notice remains. The authorized ARM64 physics image inherits root. This is CPU-only. The fixed reporting path uses the adapted upstream Windkessel and tracer routines. I preserved the previous tests and control artifacts under `blind-backup` and recorded the new verifier hashes in `b-controls/freeze` before opening the solution.

The verifier checks both edits and hashes the three fixed sources. Each batch runs a fresh isolated Python interpreter with five staged modules, acquisition arrays over stdin and fixed-size raw float64 output. No workspace output is scored. The worker checks model and report origins and input integrity. The audit hook blocks ordinary attempts to access grader files or launch subprocesses. It is not a security boundary against arbitrary native code in a shared root container. Independent fractional-delay interpolation, exponential storage integration and tail averaging check all three states, positive maps and central volume closure. A cross-check over all 60 truths gave maximum absolute state and map differences of 8.88e-16 and 4.26e-14. Invalid outputs fail immediately. The contract specifies valid acquisitions only, so malformed submissions are tested separately.

The 12 regimes have equal weight. Each contains five independent batches of 36 strips × 32 regions × 60 frames. Scoring uses both observed passages with arterial time weights, three log errors, mixed arrival and the pressure response. The contract leaves sigma, pressure and detector settings private. I selected the following settings before seeing the solver. Width is the first pulse center ±0.19 s. Motion and gaps are probabilities. Mix is the nominal weight per neighbor. The final multiplier scales the tissue transit distribution.

|Regime|dt|Width|Reset 0|Reset 1|Reset 2|Sigma|Mix|Motion|Gaps|h|Multiplier|
|---|---|---|---|---|---|---|---|---|---|---|---|""")
import ast
src=Path('tasks/bme-137-miccai-hemopic-a-physics-informed/tests/experiment.py')
for i,row in enumerate(ast.literal_eval(ast.parse(src.read_text()).body[1].value),1):
    add('|'+str(i)+'|'+'|'.join(map(str,row))+'|')
add("""
## Native Harbor 0.28.0 and manual controls

Harbor verifier times include startup. Other times come from the grader. The 600 s verifier limit exceeds four times the oracle duration. Aggregate RSS includes shared pages per process and is capped at 3 GiB. Early rejection counts only the execution failure. The full suite comprises 60 batch checks and 78 error limits.

|Run|Reward|Pass|Fail|Seconds|Peak sampled bytes|Harbor exceptions|
|---|---|---|---|---|---|---|""")
for n,d in runs.items():
    sec=d['seconds']
    exc='—'
    if n in ['oracle','nop']:
        tr=json.loads((root/n/'trial.json').read_text())
        assert tr['exception_info'] is None
        exc=0
        sec=(datetime.fromisoformat(tr['verifier']['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(tr['verifier']['started_at'].replace('Z','+00:00'))).total_seconds()
    reward=(root/n/'logs/reward.txt').read_text().strip()
    add(f"|{n}|{reward}|{d['counts']['pass']}|{d['counts']['fail']}|{sec:.6f}|{d['peak_bytes'] or '—'}|{exc}|")
add("""
The starter failed the edit check. The standalone estimator compiled but omitted the pipeline entry points. The naive fit used a median arterial curve and clipped priors. The strong control adapts the archived independent Role B solver with 20 spatial inversion iterations, edge-aware missingness weights and 17 robust Gauss–Newton iterations. It fits a two-pulse arterial model, both runs, vascular mixing, drift and delayed delivery, then fuses flow and volume priors. It failed five pooled axes. Previous uses the archived pointwise solver from a-controls with the current input recovery as specified by its launcher. Invalid returns NaN parameters. Diagnostic is a repair experiment and is excluded from discrimination counts.

To rerun manual controls from the repository root use the following commands.

```bash
id=bme-137-miccai-hemopic-a-physics-informed
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash authoring/$id/b-controls/run.sh standalone-bypass naive strong previous invalid diagnostic
docker rmi -f bmebench-b-$id:verify
```

## Exact scores

Headroom is 100 × (1 − oracle / ceiling). The target is 85% of the ceiling. Comparisons use full precision. The diagnostic column gives the private weighting experiment.

|Regime and axis|Oracle|Strong|Previous|Ceiling|Headroom %|Target|Diagnostic|
|---|---|---|---|---|---|---|---|""")
def value(n,key):return metrics[n][key]['value']
defects=[]
for key,c in oracle.items():
    cap=c['limit']
    add(f"|{key}|{c['value']}|{value('strong',key)}|{value('previous',key)}|{cap:.6f}|{margin(c):.4f}|{cap*.85:.8f}|{value('diagnostic',key)}|")
    if margin(c)<15:
        defects.append(f"{key} oracle {c['value']}, ceiling {cap:.6f}, headroom {margin(c):.4f}%, required error <= {cap*.85:.8f}.")
assert len(defects)==12
(root.parent/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
(root.parent/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2)+'\n')
