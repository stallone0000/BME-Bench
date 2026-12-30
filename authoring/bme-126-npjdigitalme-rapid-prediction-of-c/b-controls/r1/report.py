from summary import *
labels=dict(oracle="Native oracle",nop="Native nop",standalone="Standalone bypass",static="Static recovery",strong="Joint robust fit",median="Joint fit with median restarts",winner="Archived round 0 winner",reverse="Oracle in reverse order")
rows={k:load(k) for k in labels}
o=rows['oracle']
assert o[1:]==rows['reverse'][1:]
assert all(all(x['passed'] for x in rows[k])==(k in ('oracle','reverse')) for k in labels)
assert all(x['value']<=.85*x['cap'] for x in o[-21:])
doc="""# Round 1 independent verification

I reviewed the seven public files first. Their SHA-256 digests matched PUBLIC-HANDOFF.md. No paper identifiers, personal account names, internal source paths, repository or mirror links were present. The authorized physics-robotics arm64 image inherits root. The CPU task exercises sparse fiber projection, both parameter setters, sample cloning, wavefront propagation and energy-constrained treatment. The contract specifies tolerances for ties. I found no blocking ambiguity.

I preserved the previous verifier without reading it and froze the new five files in `b-controls/frozen-r1.sha256` before running the oracle or inspecting its files. The projection module is a copy of the public starter. All workload generation and reference simulation were written independently.

## Workload and scoring

The generator uses seeds 126910 through 126949. Heart i belongs to regime i modulo 4. Each regime contains ten tapered double-layer walls with permuted nodes and shuffled edges. Across regimes the mesh has 28, 30, 32 or 34 angular samples, increasing eccentricity, fiber rotation, regional contrast, cycle range and timing drift. Contact shifts have scales 4, 5, 6 and 7 ms. Artifact signs have positive probabilities 0.20, 0.45, 0.65 and 0.80. Each beat routes 240 contacts evenly across eight shuffled banks. I chose high contact coverage, short calibration gaps and the lower end of the permitted resting jitter and dropout ranges to preserve identifiability.

The independent audit in `b-controls/r1/audit.py` confirmed connected graphs, normalized projections, sorted picks, centered skew, permitted dtypes and standard-mode feasibility. The 40 hearts contain 784–952 nodes and 5,031–7,901 edges each. They include 3,180 dropouts and 191 negative candidate times. Across 540 leads, 1,095 lead-program pairs were feasible and 159 leads had a nonstandard optimal index. Standard-only treatment lost up to 1.365612 ms. In this draw optimizing programs did not change the true winning lead. The verifier checks each lead's program independently.

Mandatory families cover source and execution integrity, input preservation, numeric shape and bounds, fiber coefficients, focus, bank centering, energy prefixes, five-beat maps, per-lead predicted minima, global selection, true regret, conduction, recovery, timing, local deflections and pooled gain. All are hard gates. The four regime maxima and five pooled checks use the public weights and unrounded values. Each heart contributes equally to the means. Reference Dijkstra solves reuse only common pulse prefixes within a lead. Separate truth and reported-tissue simulations hold submitted programs fixed for map error. Rapid memory starts from probe two and treatment starts from intrinsic rest.

Harbor copies the tests into the main container. The verifier checks prefix hashes, copies the workspace without bytecode or version metadata, and launches one unprivileged worker with two CPUs. Local Python monitoring checks calls to the protected predictor, setters, clones and edge function. The evaluator reads fresh bounded numeric archives, rejects missing or invalid results and samples working memory every 80 ms. No network or custom syscall filters are needed. The process group is terminated on failure and the shell trap removes scratch files. The reverse replay checks order dependence separately so the scored worker receives exactly 40 hearts. These checks cannot prove arbitrary Python code is free of all state or deliberate instrumentation tampering.

A separate boundary replay in `b-controls/r1/negative.sh` exercised the frozen scorer on seed 126910. Exact truth and a 9e−8 coefficient perturbation passed. All 15 invalid variants failed, including a 1.1e−7 perturbation, excess map error, noncentered banks, invalid ranks, energy and optimality violations, incorrect selection, nonfinite values, shape and dtype errors, excessive archive size and invalid material bounds.

## Results

Harbor 0.28.0 Docker reported zero exceptions for both trials. Oracle verification took 48.484096 s and nop took 11.954784 s. The 600 s harness limit is 12.38 times the oracle interval. The oracle worker used 33.888680 s of 540 s and peaked at 750,751,744 sampled bytes against 3,221,225,472. The reverse-order replay matched every scored row except worker accounting.

| Run | Passed | Failed | Total | Reward |
|---|---:|---:|---:|---:|
"""
for k,v in rows.items():
    p=sum(x['passed'] for x in v)
    doc+=f'| {labels[k]} | {p} | {len(v)-p} | {len(v)} | {float(p==len(v))} |\n'
doc+="""
Counts include only checks reached. An invalid source stops before simulation. The starter raises NotImplementedError. The standalone control retains the joint solver and replaces the supplied class. The static control fits resting probes and fixes gains at 0.4. The strong control initializes with robust probe fitting, searches all focus candidates and uses 14 joint Gauss–Newton steps with robust weights, finite differences through rapid beats, contact elimination and centered bank effects. It enumerates feasible programs with exact physics. A second fit adds median contact restarts and runs 20 iterations. The archived submission was copied unchanged after checking all three file hashes.

## Error ceilings

Headroom is 100 × (ceiling − oracle) / ceiling. Values below are rounded for display.

| Axis | Oracle | Joint | Median | Ceiling | Headroom |
|---|---:|---:|---:|---:|---:|
"""
for x,y,z in zip(o[-21:],rows['strong'][-21:],rows['median'][-21:]):
    v=x['value']
    h=x['cap']
    doc+=f"| {x['name']} | {v:.9f} | {y['value']:.9f} | {z['value']:.9f} | {h} | {100*(1-v/h):.2f}% |\n"
for key,cap in [('regret',.45),('propagation',1e-5)]:
    values=[max(x.get('value',x.get('error')) for x in rows[k] if x['name']==key) for k in ('oracle','strong','median')]
    doc+='| Maximum '+key+' | '+' | '.join('%.10g'%x for x in values)+f' | {cap} | {100*(1-values[0]/cap):.2f}% |\n'
doc+="""
For example, heart 23 (seed 126933) gives the joint solver conduction error 12.529913419 and recovery error 0.363670047 ms against ceilings 2.40 and 0.245 ms. The joint solver passes all 40 focus, propagation, program, selection and regret checks.

## Reproduction

From the repository root run `bash authoring/"""+a.name+"""/b-controls/native-r1.sh` to recreate the two native jobs. This removes the previous two named job directories. For controls use the following commands from the same root.

```bash
id="""+a.name+"""
b=authoring/$id/b-controls/r1
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" standalone static strong median winner
bash "$b/reverse.sh"
bash "$b/negative.sh"
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$b/audit.py:/audit.py:ro" -e PYTHONPATH=/tests bmebench-b-$id:verify python3 /audit.py
docker rmi -f bmebench-b-$id:verify
```

Native results are under `synth/b-verify-jobs` in the task's oracle and nop jobs. Control results and logs are under `b-controls/r1`.
"""
(a/'B-REPORT.md').write_text(doc)
