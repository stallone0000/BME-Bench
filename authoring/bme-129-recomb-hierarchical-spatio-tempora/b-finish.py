from pathlib import Path
import json
a=Path(__file__).resolve().parent
def load(run):
    return json.loads((a/'b-runs'/run/'results.json').read_text())
o=load('reference-oracle')
s=load('reference-strong')
assert len(o['cases'])==len(s['cases'])==20
report=(a/'b-evidence.md').read_text().splitlines()
report[1:1]=['''
**Needs Role A repair.** The competent polarity-aware solver earned 1.0 on the independent suite, passing all 72 individual limits and all six pooled limits. The earlier winner failed every numerical limit. The difference is a discrete search that scores each sign change in the context of the whole run, allowing neighboring temporal states to influence the decision.

The smallest oracle margin was 27.913% on weak-motion power, above the 15% minimum and outside the preferred 15–24% range. Across all 78 comparisons, the largest strong-to-oracle error ratio was 1.0722301691055507, also on weak-motion power (index 9, seed 929044). Preserving 15% oracle margin requires a ceiling at least 1/0.85 ≈ 1.17647 times the oracle error. Tightening any combination of these ceilings while preserving that margin cannot reject this control.

For the next revision, retain b-controls/strong as a required control. Test whether joint changes to adjacent pairs across multiple consecutive weakly observed windows improve on single-pair descent. Calibrate on independent draws with realistic combined acquisition losses and verify that a solver addressing those joint changes consistently separates on at least two regimes before fixing limits. Avoid relying on an orientation-blind fit or a one-pass framewise sign choice as the strongest comparator.
''']
report+=['## Cross-check on the supplied grader','',
         'The separate replay in b-controls/reference.sh used the archived supplied tests in b-prior/tests with unchanged submissions. This grader counts source and memory, twelve regimes and six pooled decisions. Oracle passed %s/20 and strong passed %s/20. The raw files are in b-runs/reference-oracle and b-runs/reference-strong.'%(o['counts']['pass'],s['counts']['pass']),'',
         '| Pooled axis | Oracle | Strong | Ceiling |','|---|---:|---:|---:|']
for x,y in zip(o['cases'][-6:],s['cases'][-6:]):
    report.append(f"| {x['name']} | {x['score']} | {y['score']} | {x['limit']} |")
for run in (o,s):
    print(run['counts'],[c['name'] for c in run['cases'] if not c['pass']])
(a/'B-REPORT.md').write_text('\n'.join(report)+'\n')
