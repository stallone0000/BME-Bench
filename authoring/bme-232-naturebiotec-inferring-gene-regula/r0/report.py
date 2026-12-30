from stats import *
import json
s=json.loads(Path('seed_spec.json').read_text())
for name in ('dev','fresh'):
    assert analyze(name+'-1')==analyze(name+'-2')
    assert all(Path(name+'-'+i).read_text().splitlines()[-1]=='1' for i in '12')
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for name in controls:
    assert Path('log-'+name).read_text().splitlines()[-1]=='0'
dev=analyze('dev-1')
fresh=analyze('fresh-1')
strong=analyze('log-strong_competent_baseline')
failed=sum(bool(x) for x in strong[2])
assert sum(len(x)>=2 for x in strong[2])>=4
assert sum(x>c for x,c in zip(strong[1],pool))>=2
for run in [dev,fresh]:
    assert all(.15<=1-x/c<=.24 for x,c in zip(run[1],pool))
    assert not any(run[2])
report="""# Role A · Round 0

## System and scope

This task estimates a cell-context regulatory network from imperfectly registered RNA and accessibility pseudo-bulks. It is an offline inverse problem over synthetic target loci. There are no external weights, clinical data, real gene identifiers or model downloads. The pinned source, preprint versus issue dates and paper-to-code mapping are in PROVENANCE.md.

The verifier builds 1,536 distinct gene instances in 12 regimes. Simulated count profiles have motif-correlated log intensities, Poisson sampling, accessibility censoring and standardization. Each 64–16 atlas network has a calibrated local first-layer shift. Its signed support law uses the Fisher displacement helper and normalized motif Laplacian. The original training loop is replaced by inverse calibration. The verifier checks agreement of its prior energy with the upstream helper at every true shift. Matched TF/RE profiles run through the original Net.forward. The resulting expression assay has Markov-correlated barcode errors and jointly damaged triplets with correlated RNA noise.

The panel families in order cover ordinary registration, persistent registration and stronger motif coupling, frequent damage under weak coupling, high RE censoring, high noise with a shared component, strong smoothing at larger support, weak registration persistence and sparse access, burst-heavy libraries, short panels under strong motif coupling, long barcode runs, extreme shared error with censoring, and combined shift/dropout/damage. Only tiny schema data are public.

Both extension points are in the trimmed source. The worker calls the transfer function and gives its adjusted model to the edge routine. The parent loads only digest-checked frozen prefixes, reconstructs the model, checks all four signed allocations by a separate subset calculation and uses upstream binding cosine and mean absolute strengths in scoring. It evaluates expression on twenty clean held-out probes. The authorized compose override is unnecessary. CPU runs fit the budget on ARM64. Harbor 0.28.0 parsed task.toml. Docker trials used the designated dev tag, network disabled, 2 CPUs, all four requested thread variables at 2, memory limited to 3 GiB, and automatic removal. Small kernels use one PyTorch thread internally.

## Reference and generalization

The reference enumerates admissible signed shifts and factors the fixed hidden rows out of the repeated forward evaluations. For every shift it integrates over correlated triplet errors and damage, then sums over the registration chain, using the supplied recording probabilities as the registration model. This is a conditional working likelihood. It does not additionally estimate registration odds from profile coexpression. The reference returns a likelihood-and-prior weighted average of signed changes. It allocates the resulting nonlinear response with a cached linear transform of all masked responses. No stochastic fitting or timing threshold determines accuracy.

Development seed 761039 and calibration seed 326852 informed the thresholds. The first exploratory run used fewer genes and root ratios. Final caps use weighted squared errors and distinguish three difficult regimes on transfer and binding. These caps were fixed before the independent rerun at seed 71499251. The private stress launcher changes only the seed and test directory in a temporary container copy. Two clean runs of each suite produced identical logged per-regime scores through nine decimal places. Raw logs are dev-1, dev-2, fresh-1 and fresh-2.

Headroom is 100 × (1 − loss / cap). Worst means the regime with the largest fraction of its own cap. The five pooled losses are the binding continuous axes. The individual ceilings guard against local collapse. The fresh RE maximum has more room than the pooled target band, below the 28% ceiling. We kept the independent test untouched.

| Readout | Pooled cap | Dev loss / margin | Fresh loss / margin | Worst dev loss / cap / margin | Worst fresh loss / cap / margin |
|---|---:|---:|---:|---:|---:|
"""
def score(x,c,show=False):
    return f'{x:.7f} / '+(f'{c:.3f} / ' if show else '')+f'{100*(1-x/c):.2f}%'
for i,name in enumerate(['Transfer','Binding','TF edges','RE edges','Expression']):
    c=pool[i]
    report+=f'| {name} | {c:.3f} | {score(dev[1][i],c)} | {score(fresh[1][i],c)} | {score(*dev[3][i],True)} | {score(*fresh[3][i],True)} |\n'
report+="""
Hard gates have no percentage slack. All 1,536 cases per run satisfied frozen-source identity, shape, finiteness, coordinate and mass limits and the 2e−6 per-entry signed audit. All 60 individual and five pooled comparisons passed on each run. Time below is the verifier loop through case 1,536, including worker startup. Container memory.peak includes both processes.

| Run | Reward | Seconds | 600 s / loop | Peak MiB |
|---|---:|---:|---:|---:|
"""
for name in ['dev-1','dev-2','fresh-1','fresh-2']:
    lines=Path(name).read_text().splitlines()
    secs=float(lines[-4].split()[-1])
    peak=int(lines[-2].split()[1])/2**20
    report+=f'| {name} | 1.0 | {secs:.2f} | {600/secs:.2f}× | {peak:.1f} |\n'
report+="""
## Mechanical controls

The executable installers in a-controls use the same container wrapper and test.sh. The strong control uses exhaustive marginal MAP for the latent ternary vector, including the full motif/Fisher prior, all registration paths, Gaussian mixtures and the exact same signed edge audit as the reference. It is a complete discrete estimator. Uncertain loci penalize committing to one support when continuous shifts are allowed. Both the strong estimator and the reference use mixed float32/float64 inference and float64 audits.

| Control | Reward | First failing gate or pooled losses in contract order |
|---|---:|---|
| nop | 0.0 | Unimplemented transfer |
| standalone_bypass | 0.0 | Full alternative predictor under a different entry point leaves transfer unimplemented |
| decoupled_or_static | 0.0 | 1, 1, 1, 1, 1 across all 12 regimes, exact frozen-model allocation |
| strong_competent_baseline | 0.0 | """+', '.join(f'{x:.7f}' for x in strong[1])+f""" |

MAP misses {failed} regimes, including {sum(len(x)>=2 for x in strong[2])} on two or more axes. This is a numerical control result. No external solver model was trialed.

| Regime | Transfer | Binding | TF | RE | Expression | Missed axes |
|---|---:|---:|---:|---:|---:|---|
"""
for i,(row,f) in enumerate(zip(strong[0],strong[2])):
    report+=f'| {i+1} | '+' | '.join(f'{x:.7f}' for x in row)+' | '+(', '.join(['transfer','binding','TF','RE','expression'][j-1] for j in f) or 'none')+' |\n'
Path('A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['motif graph and Fisher constrained first-layer transfer','paired RNA and chromatin registration under correlated noise','nonlinear signed TF and RE attribution','embedding binding and held-out target expression'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
