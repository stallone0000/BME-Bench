from pathlib import Path
import json
from hashlib import sha256

base = Path(__file__).resolve().parent
author = base.parent
task = author.parents[1]/"tasks"/author.name
seed = json.loads((author/"seed_spec.json").read_text())
names = ["Ipsilateral salivary","Contralateral salivary","Swallowing","Bath","Residual"]
group = [.194,.187,.178,1.44,.741]
controls = ["nop","standalone_bypass","decoupled_or_static","strong_competent_baseline"]
suites = {"dev":202612300,"unseen":8172631,"fresh":31012027}

def load(d, reward):
    result=json.loads((d/"results.json").read_text())
    assert (d/"reward.txt").read_text().strip()==str(float(reward))
    assert result["counts"]["total"]==590 and (result["counts"]["pass"]==590)==bool(reward)
    fam=result["families"]
    regs=[v for k,v in fam.items() if k.startswith("regime_")]
    pool=fam["pooled_sla_and_resources"]
    if reward:
        assert len(regs)==12 and all(v["pass"]==45 for v in regs)
        assert pool["metrics"]["wall_sec"]<=570
        assert all(.15 <= 1-v/limit <= .24 for v,limit in zip(pool["pooled"].values(),pool["pooled_limits"].values()))
    return dict(regs=regs,pool=pool,passed=result["counts"]["pass"],metrics=pool["metrics"])

def scores(x):
    return [v["means"] for v in x["regs"]], x["pool"]["pooled"]

def vals(x):
    return list(x["pool"]["pooled"].values())

def worst(x):
    return [max(v) for v in zip(*(list(r["means"].values()) for r in x["regs"]))]

def fmt(arr):
    return " | ".join(f"{v:.7f}" for v in arr)

for line in (base/"frozen.sha256").read_text().splitlines():
    h,p=line.split()
    assert sha256((task/p).read_bytes()).hexdigest()==h
data={}
for suite in suites:
    for i in (1,2):
        name=suite+str(i)
        data[name]=load(base/name,1)
        assert int((base/name/"peak").read_text())<3*1024**3
    assert scores(data[suite+"1"])==scores(data[suite+"2"])
wrong={k:load(base/k,0) for k in controls}
harbor={}
for agent in ["oracle","nop"]:
    root=base/"harbor"/("sql-bme219-"+agent)
    job=json.loads((root/"result.json").read_text())
    assert job["stats"]["n_errored_trials"]==0 and job["stats"]["n_completed_trials"]==1
    harbor[agent]=load(next(root.glob("*/verifier")),int(agent=="oracle"))
assert scores(harbor["oracle"])==scores(data["dev1"])
assert max(x["metrics"]["wall_sec"] for x in [harbor["oracle"],data["dev1"],data["dev2"],data["unseen1"],data["unseen2"]])<=120
limits=list(data["dev1"]["pool"]["pooled_limits"].values())
assert limits==[.159,.162,.151,1.378,.58]
report=[]
def add(s):
    report.append(s)
add("""# Role A repair and revalidation

## Scope

Role B reproduced six empty-field crashes, excessive organ losses in the dense libraries and an excessive residual on the completed regimes. The original Harbor result was 559/590. This repair changes only `solution/planning.py` in the task. The nine public digests, inference implementation, solve script, license and Role B verifier remain unchanged. Private evidence is under `repair/`. It supersedes the original calibration logs and earlier development harness.

## Execution path and fixes

* The supplied binary graph evaluates independent incoming transmissions. Each side combines the two scans through its confusion matrices. Each paired draw goes through both unilateral priors, the bilateral prior and the actual bilateral posterior. A subset sum over each posterior gives all 256 joint omission risks. The verifier traces these calls and independently checks the arrays to 2e-9. The standalone control exercises the same interface with direct state products and fails the call checks.
* A diagnostically eligible empty prescription gets a float64 zero vector. K is floored only for scoring. All other cases retain up to three lowest mean risks for each of K and K+1 among the positive-inclusive, strictly credible masks. The planner skips infeasible candidates and searches remaining eligible masks if the shortlist has no feasible delivery.
* All beam columns enter each LP, including shared columns. One weight vector covers the selected targets under all three setups. Every solve enforces the weight box, target ceiling at all levels, cord ceiling and 36 organ envelopes capped at 0.95. Per-column low-dose subregions initialize the objective. The next LP uses the eight lowest worst-setup doses of each delivered structure. The iteration stops at a repeated active set or six solves. Each candidate is rescored with its actual spared volumes. This is a deterministic heuristic with no claim of global optimality.
* The final score uses the mean of the three normalized organ losses plus 14 times normalized bath and 5.46 times normalized residual. Bath and residual receive more weight because the inner solves already promote organ sparing. The normalizers are the public pooled limits. No case identifiers, inferred regime labels, previous cases, seeds or grader data enter the solution.

The paper provides the drainage, observation and joint risk model. The setup matrices and dose constraints are synthetic engineering extensions. See PROVENANCE.md for the mapping and limits of interpretation.

## Validation

The ARM64 CPU image was built from the unchanged environment with the authorized dev tag. Each manual run used a fresh network-disabled 3 GiB container with two CPUs and the four thread caps set to two. From this authoring directory use `./run.sh LABEL oracle [BASE]` or substitute a control name. The default runs the frozen tests directly. The two independent stress suites substitute only the RNG base in a temporary verifier copy and redirect its launcher to that copy. All 480 phantoms per suite regenerate, with the same regime definitions, reference, boundary tests, scoring and cutoffs. Each row pair has exactly equal 60 regime means and five pooled results. The first stress suite was also used to evaluate an alternative initialization after the solution was frozen. It did not change the submitted solution.

| Run | RNG base | Passed | Reward | Seconds | Peak RSS MiB | Cgroup peak MiB | CPU cores | 570 s ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for name,v in data.items():
    q=v["metrics"]
    add(f'| {name} | {suites[name[:-1]]} | 590/590 | 1.0 | {q["wall_sec"]:.3f} | {q["peak_rss_mib"]:.2f} | {int((base/name/"peak").read_text())/2**20:.2f} | {q["avg_cores"]:.3f} | {570/q["wall_sec"]:.1f}× |')
add(f"""
Harbor 0.28.0 in Docker returned 1.0 for oracle ({harbor['oracle']['passed']}/590, {harbor['oracle']['metrics']['wall_sec']:.3f} s verifier) and 0.0 for nop ({harbor['nop']['passed']}/590). Both jobs completed with zero exceptions. Native oracle means match the dev repeats exactly.

On the frozen suite and the first independent seed the four manual verifier times were 30.3–34.5 s. The native Harbor oracle retained {570/harbor["oracle"]["metrics"]["wall_sec"]:.2f}× against 570 s and {600/harbor["oracle"]["metrics"]["wall_sec"]:.2f}× against 600 s. During the additional fresh2 repeat the host one-minute load exceeded 60 on 20 logical CPUs. This repeat consumed {data["fresh2"]["metrics"]["cpu_sec"]:.3f} CPU seconds. Its {data["fresh2"]["metrics"]["wall_sec"]:.3f} s wall time exceeded the 120 s engineering target and reduced the 600 s ratio to {600/data["fresh2"]["metrics"]["wall_sec"]:.2f}×. The shared host cannot guarantee a fourfold margin under that load. No time limit was extended.

## Headroom

Margins use 100 × (1 − value / limit) before rounding. Worst is the maximum of the twelve regime means for each axis. The five pooled ceilings are the binding trade-offs. The separate regime guards are unchanged and can have larger margins.

| Gate | Loss | Limit | Dev | Margin | Unseen | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
for gate,func,bounds in [("Pooled",vals,limits),("Worst",worst,group)]:
    for i,limit in enumerate(bounds):
        row=f"| {gate} | {names[i]} | {limit:.3f} |"
        for key in suites:
            value=func(data[key+"1"])[i]
            row+=f" {value:.7f} | {100*(1-value/limit):.2f}% |"
        add(row)
add("""
All five pooled axes fall in the requested 15–24% band on each suite. The three organ endpoints and residual also reach the more demanding 18–24% repair target on both new seeds. Bath reaches 17.12% and 16.76% on those seeds, below the 18% target. A second initialization giving higher priority to bath increased organ loss for little bath benefit. No grading thresholds changed. Some nonbinding worst-regime margins exceed 28%, as shown above.

## Mandatory checks per run

| Gate | Passed | Coverage |
|---|---:|---|
| Integrity and direct evidence | 30/30 | Pinned graph, modalities, model prefixes, bytecode and unit checks |
| Boundaries and invariance | 12/12 | Includes B08 empty mask, D and B extremes, exact percentile index, repeatability |
| Regime phantoms | 480/480 | Both distributions, positive inclusion, strict quantile, weight limits, all target, organ and cord checks at 1,440 setups |
| Regime means | 60/60 | Five upper bounds in each of twelve regimes |
| Pooled and resources | 8/8 | Five pooled losses, time, memory and CPU |

The six extra private analytic checks in `repair/regression.py` cover zero dose, shared columns without an owning target, shifted hot spots with cord exposure, infeasible first choices, exhaustion of the shortlist and useful expansion. There are no percentage margins on categorical checks or exactly active constraints.

## Controls

All four use the same frozen verifier and starter image. A dash means no complete score was available. Regime failures below count measured mean violations only.

| Control | Passed | Reward | Ipsi | Contra | Swallowing | Bath | Residual | Regimes failing ≥2 axes | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for k,x in wrong.items():
    complete="pooled" in x["pool"]
    multi=sum(v["fail"]>=2 for v in x["regs"]) if complete else "—"
    add(f'| {k} | {x["passed"]}/590 | 0.0 | {fmt(vals(x)) if complete else "— | — | — | — | —"} | {multi} | {x["metrics"]["wall_sec"]:.3f} |')
strong=wrong[controls[-1]]
assert all("means" in v and v["fail"]>=2 for v in strong["regs"])
add("""
The untouched starter leaves assessment unimplemented. The bypass computes its own posterior and omits required calls. The static control chooses the lowest-risk minimum-size mask and minimizes full-volume envelopes. The strong control uses exact inference, the same risk shortlist and scalarization, robust full-volume initialization and iterative active-volume refinement with best-iterate retention. It passes the individual phantoms but exceeds all three organ limits in every regime.

## Per-regime comparison on the frozen suite

| Regime | Method | Ipsi | Contra | Swallowing | Bath | Residual |
|---|---|---:|---:|---:|---:|---:|""")
for i,k in enumerate([k for k in json.loads((base/"dev1/results.json").read_text())["families"] if k.startswith("regime_")]):
    for method,v in [("Oracle",data["dev1"]),("Strong",strong)]:
        add(f'| {k} | {method} | {fmt(v["regs"][i]["means"].values())} |')
add("""
## Contract and anonymity

The contract fixes the side and bit order, paired draw weighting, scan missingness, index interpolation, strict risk comparison, all setup and sample indices, dimensionless doses, inclusive safety tolerances, tie treatment and aggregation order. A single pretreatment assessment has no time alignment or padding. The public smoke checks shapes only. The public audit verified source anonymity, executable mode, resource declarations and absence of host and mirror identifiers. The license matches the upstream LICENSE byte for byte outside the workspace.
""")
(author/"A-REPORT.md").write_text("\n".join(report))
status=dict(status="ready_for_b",task_id=seed["task_id"],subdomain=seed["subdomain"],stack=seed["stack"],
            gpu_required=False,repo_url=seed["repo_url"],commit_sha=seed["head_sha"],
            real_system_mechanisms=["bilateral binary drainage graph and paired multimodal evidence","draw-wise joint occult disease risk for all coverage masks","robust three-setup fluence optimization and partial-volume sparing"],
            wrong_controls_failed=len(wrong),strong_baseline_failed_regimes=sum(v["fail"]>=2 for v in strong["regs"]),
            harbor_oracle_reward=1.0,harbor_nop_reward=0.0,total_hidden_cases=590,
            oracle_verify_sec=harbor["oracle"]["metrics"]["wall_sec"],
            pooled_headroom_pct={k:data[k+"1"]["pool"]["pooled_headroom_pct"] for k in suites})
(author/"A-STATUS.json").write_text(json.dumps(status,indent=2)+"\n")
