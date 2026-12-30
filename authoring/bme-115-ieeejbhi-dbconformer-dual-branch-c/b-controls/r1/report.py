from pathlib import Path
import json
import datetime
here = Path(__file__).resolve().parent
author = here.parents[1]
id = author.name
jobs = author.parents[1]/'synth/b-verify-jobs'
rows = {}
times = {}
def collect(label,path):
    r = json.loads((path/'results.json').read_text())
    rows[label] = (r,(path/'reward.txt').read_text().strip())
for agent in ['oracle','nop']:
    folder, = (jobs/(id+'-'+agent)).glob('*/verifier')
    collect('Harbor '+agent,folder)
    record = json.loads((folder.parent/'result.json').read_text())
    assert record['exception_info'] is None
    start,end = [datetime.datetime.fromisoformat(record['verifier'][k].replace('Z','+00:00')) for k in ('started_at','finished_at')]
    times[agent]=(end-start).total_seconds()
for name in ['nop','standalone-bypass','static','strong','round0','malformed']:
    collect(name,here/name/'logs/verifier')

def slas(key):
    return {(v['family'],v['name']):v for v in rows[key][0]['cases'] if 'limit' in v}
oracle = slas('Harbor oracle')
strong = slas('strong')
assert len(oracle)==len(strong)==42
lines = ['''# Round 1 independent verification

## Scope and independence

The public SHA-256 manifest matched all ten files. The only link was the generic license. I found no source attribution, paper identifiers, private paths, usernames, hostnames or mirrors in the public context. The neuro-signal ARM64 base inherits root. The starter retains the calibrated temporal and spatial encoders, attention pooling, fusion classifier and chronological covariance. No GPU is requested.

I archived the previous tests unopened. The new verifier was frozen in `b-controls/freeze.sha256` before solution inspection. Run `sha256sum -c` against that file from the task tests directory. The parent generates 72 windows with NumPy seeds [97021, regime index starting at 1, replicate starting at 0]. It sends one packet over a pipe and reads fixed-size numeric responses before advancing. Each subject starts a fresh isolated Python interpreter. Candidate files are imported from the workspace. No submitted prediction files are read.

## Coverage

Each of the six families has two subjects, six windows per subject and two electronics calibrations per subject. Bridge emphasizes dense high conductance. Blink adds large correlated eye pulses. Motion raises broadband witness energy. Burst increases unmarked contact transients. Blackout adds simultaneous three-sample losses. Combined stacks the disturbances and raises noise. All include endpoint conductances and delays, gain feedback across missing samples, saturation censoring, grouped loss, spikes and resets. The generator audit found 12.13–15.93% missing entries per window and 2–28 instants per window with every channel missing.

The full run has five source and AST checks, five checks per window, 42 quantitative comparisons and one memory check. The window checks cover field support, controller continuity, covariance and whitening, graph execution and telemetry, and decision preservation. There are 45 confident clean decisions. Hooks record inputs and outputs of all six required modules. The parent replays a separate frozen backbone on both submitted and clean aligned signals. It weights windows equally in pooled RMS and uses the worse subject RMS in each regime. Every check is mandatory. Integration failures short-circuit. Malformed submissions are tested privately since the contract only admits well-formed input packets.

The wrapper initializes a failing result before launching the 540-second timed process. It removes temporary files on exit. A monitor samples combined resident pages every 50 ms. The root container is shared under the contract's prohibition on process or grader interference.

## Results

| Run | Pass | Fail | Total evaluated | Reward | Peak sampled bytes |
|---|---:|---:|---:|---:|---:|''']
for name,(rec,reward) in rows.items():
    c = rec['counts']
    lines.append(f"| {name} | {c['pass']} | {c['fail']} | {c['total']} | {reward} | {rec.get('peak_bytes') or 'unsampled'} |")
lines.append(f"""
Native Harbor 0.28.0 had zero exceptions. Oracle verification took {times['oracle']:.6f} s and nop took {times['nop']:.6f} s. The 600 s budget is {600/times['oracle']:.2f} times oracle verification time. Trial logs are in `synth/b-verify-jobs/{id}-{{oracle,nop}}`.

The bypass uses a standalone tensor module. Static regresses witnesses, projects onto the supplied subspace and band, and assumes unit gain. The malformed control returns float32 fields. Round 0 uses the archived winning source files unchanged. The independent strong solver jointly fits band-limited coefficients, pickup, conductances, delays and base gain with bounded L-BFGS-B and a three-stage Cauchy loss. It propagates the exact buffered gain recursion and its reverse derivative, caches calibration and carries chronological alignment. The private audit checked 27 directional derivatives on reset and continuation windows with maximum scaled discrepancy 2.77e-8.

## Numerical comparisons

Headroom is 100 × (1 − oracle / ceiling). Scores below use round-trip decimal representations. All comparisons use full precision.

| Scope | Axis | Oracle | Strong | Ceiling | Oracle headroom | Strong verdict |
|---|---|---:|---:|---:|---:|---|""")
for (f,k),r in oracle.items():
    v = strong[f,k]
    lines.append(f"| {f} | {k} | {r['value']} | {v['value']} | {r['limit']} | {100*(1-r['value']/r['limit']):.3f}% | {'pass' if v['pass'] else 'fail'} |")
lines.append(f"""
## Reproduction

From the repository root on the ARM64 host, with the local base image installed, run

```bash
id={id}
docker build --network none -t bmebench-b-$id:verify tasks/$id/environment
authoring/$id/b-controls/r1/check.sh strong static standalone-bypass nop round0 malformed
docker rmi -f bmebench-b-$id:verify
```

Each private control directory retains its own `logs/verifier/results.json`. The native jobs use the same frozen tests. The manual replay uses a fresh container for each control.""")
repeat=json.loads((here/'repeat/logs/verifier/results.json').read_text())
assert repeat['cases']==rows['strong'][0]['cases']
assert rows['strong'][1]=='1.0'
assert all(rows[k][1]=='0.0' for k in ('round0','nop','static','standalone-bypass','malformed'))
assert rows["Harbor oracle"][1]=="1.0" and rows["Harbor nop"][1]=="0.0"
lines[0:1] = lines[0].split("\n",1)
lines.insert(1, """
## Decision

**needs_a_repair**. A standard bounded optimizer with the documented forward model passed all 408 checks twice. Both runs produced identical case records. The strong baseline failed zero axes and zero regimes. The oracle's closest limit still had 79.43% headroom. The public thresholds and this independently generated stress distribution do not discriminate the two implementations.

The archived Round 0 winner failed 114 checks, including all 42 numerical comparisons. Its pooled field error was 0.3955033878650982 against 0.0485. The standalone module failed the Backbone subclass check and the malformed control failed the float64 check. Worker failures are recorded as execution failures. See `b-controls/r1/check.log` for the worker diagnostics.

The counterexample is `b-controls/r1/strong/alignment.py` together with its telemetry adapter. On Combined, temporal RMS was 0.015425895009854517 for the oracle and 0.02154846547620094 for the strong control against 0.075. Margin RMS was 0.03106674208219122 and 0.0463252706521472 against 0.202. Even the strong control's closest score consumed only 28.73% of its limit.

For Role A, specify the intended severity ranges for sensor noise relative to field RMS, spatial conditioning, and contiguous blackout duration. The contract currently leaves these open. Recalibrate on independent subjects against the supplied strong control. For scale, limits of 0.0193 and 0.039 on the two Combined axes would leave approximately 20% oracle headroom on this sample and reject the baseline twice. These illustrative values need validation across seeds before adoption. No thresholds or fixtures were changed after inspecting results.
""")
(author/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
