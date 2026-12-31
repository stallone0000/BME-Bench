from pathlib import Path
import json, ast,re,sys
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
base=Path('before/tests')
orig=(base/'generator.py').read_text()
seeds=ast.literal_eval(re.search('REGIME_SEEDS = ({[^}]+})',Path('stress_cal/generator.py').read_text())[1])
x,y=[json.load(open(folder+'/results.json'))['metrics'] for folder in sys.argv[1:3]]
bounds={}
for regime in x:
    fraction=.795 if regime=="pooled" else .748
    bounds[regime]=[round((x[regime][m]['value']+y[regime][m]['value'])/(2*fraction),6) for m in x[regime]]
print(bounds)
# Retain the original protocol and add controlled library preparation shifts.
gen=orig.replace('def generate_panel(regime: str, seed: int):','def generate_panel(regime: str, seed: int, *, preparation=None):').replace('    cfg = REGIME_CFG[regime]','''    cfg = REGIME_CFG[regime]
    if preparation is not None:
        cfg = cfg.copy()
        for key, factors in PREPARATIONS.items():
            cfg[key] *= factors[preparation]''')
gen+='''
# Independent library preparations. Cross each with all acquisition schedules.
PREPARATIONS = {
    "fstart_sigma": (1.25, .85, .90),
    "fstart_outlier": (1.15, 1., .85),
    "p_sr_dropout": (.85, 1.25, .90),
    "isoform_conc": (1.10, 1.10, .80),
    "p_neighbor_umi": (.90, .90, 1.20),
}
PREP_SEEDS = '''+repr(seeds)+'''
COMBINED_LIMITS = '''+json.dumps(bounds,indent=4)+'''\n'''
verify=(base/'verify.py').read_text().replace('    LIMITS,','    LIMITS, COMBINED_LIMITS, PREP_SEEDS,').replace('import json','import json\nimport hashlib\nimport resource')
verify=verify.replace('        regime_means = {}','        commitments = hashlib.sha256()\n        regime_means = {}').replace('                sc = score_panel(panel, outs)','                commitments.update(json.dumps(outs, separators=(",", ":")).encode())\n                sc = score_panel(panel, outs)')
verify=verify.replace('        # Final read-only','''        def check_limits(scope, values, limits):
            metrics_report[scope] = {}
            for metric, ceiling in zip(METRIC_ORDER, limits):
                value = values[metric]
                margin = 100 * (ceiling - value) / ceiling
                metrics_report[scope][metric] = dict(
                    value=value, limit=ceiling, passed=value <= ceiling,
                    headroom_pct=round(margin, 2))
                add_case(scope, f"{scope}_{metric}", value <= ceiling,
                         f"val={value:.6f} limit={ceiling:.6f} headroom={margin:+.2f}%")

        combined = {}
        for reg in REGIME_ORDER:
            extra = []
            for idx in range(PANELS_PER_REGIME):
                panel = generate_panel(reg, PREP_SEEDS[reg] + idx, preparation=idx % 3)
                outs = worker.run_panel(
                    panel["whitelist"], panel["short_reads"], panel["fragment_starts"],
                    panel["batches"], check_immut=(idx < 3))
                commitments.update(json.dumps(outs, separators=(",", ":")).encode())
                extra.append(score_panel(panel, outs))
            for i in range(3):
                subset = extra[i::3]
                values = {m: sum(p[m] for p in subset) / len(subset) for m in METRIC_ORDER}
                check_limits(f"{reg}_prep{i}", values, [1.5 * v for v in COMBINED_LIMITS[reg]])
            combined[reg] = {
                m: (regime_means[reg][m] + sum(p[m] for p in extra) / len(extra)) / 2
                for m in METRIC_ORDER}
            check_limits(f"combined_{reg}", combined[reg], COMBINED_LIMITS[reg])

        pooled = {m: sum(combined[r][m] for r in REGIME_ORDER) / 4 for m in METRIC_ORDER}
        check_limits("combined_pooled", pooled, COMBINED_LIMITS["pooled"])
        add_case("causal_streaming_and_invariants", "additional_batches_valid", True,
                 f"All additional batches validated. Output SHA-256 {commitments.hexdigest()}")

        # Final read-only''').replace('        write_results(cases, families_summary, metrics_report, elapsed)','''        print("Peak worker RSS KiB", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write_results(cases, families_summary, metrics_report, elapsed)''')
for name,src in [('generator.py',gen),('verify.py',verify)]:
    path=t/'tests'/name
    compile(src,name,'exec')
    temp=path.with_suffix('.tmp')
    temp.write_text(src)
    temp.replace(path)
contract=Path('before/CONTRACT.md').read_text()
contract=contract.replace('There are four regimes in table order with nineteen independent panels each.', 'The primary suite has four regimes in table order with nineteen independent panels each.').replace('All 25 values','All 25 primary values')
rows='\n'.join('| '+r+' | '+' | '.join(f'{v:.6f}' for v in row)+' |' for r,row in bounds.items())
contract=contract.replace('Passing all checks earns', '''### Robustness across library preparations

An additional nineteen independent panels per regime vary fragment dispersion, capture, expression skew and UMI crowding. They use the same observation rules, interfaces and losses. Each panel has its own stream. In each regime, additional panel indices 0 through 18 cycle through three preparation conditions in order, with indices 0, 3, 6 and so on in the first condition. No condition label is supplied.

* For each of these twelve regime and preparation combinations, average each loss over its seven or six panels in increasing index order. Each mean must be at most **1.5 times the combined regime limit** below.
* For each regime, average each loss over all nineteen additional panels in index order. The combined regime loss is the sum of the primary mean and this additional mean divided by two.
* The combined pooled loss is the sum of the four combined regime losses in table order divided by four. Both levels must satisfy the following table. Use the same unrounded binary64 arithmetic and built-in sums throughout.

| Combined | Spatial | Family | Phantom | Lost representative | Escape |
|---|---:|---:|---:|---:|---:|
'''+rows+'''

Passing all checks earns''')
(t/'environment/CONTRACT.md').write_text(contract)
