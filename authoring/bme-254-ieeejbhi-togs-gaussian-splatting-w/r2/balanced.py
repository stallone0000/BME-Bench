from pathlib import Path
import json
a=Path.cwd().parent
p=a.parents[1]/'tasks'/a.name/'tests/run_verifier.py'
s=Path('phase2/run_verifier.py').read_text().replace('STUDIES_PER_REGIME = 32','STUDIES_PER_REGIME = 48').replace('all 128','all 192')
s=s.replace('SEED_BASE = 4268401','SEED_BASE = 0')
s=s.replace('seed = SEED_BASE + block * 153318100156885 + r_idx * 1000 + offset','''base = (4268401, 78336333276927, 78730472668539)[block]
            seed = SEED_BASE + base + r_idx * 1000 + offset''')
# The exact arithmetic lower bound allows failure without spending the full
# budget on a submission that has already lost every protocol.
s=s.replace('    try:\n        # Import handshake','    early = False\n    try:\n        # Import handshake')
s=s.replace('                regime_scores[reg_name].append(sc)','''                regime_scores[reg_name].append(sc)
                # Errors are nonnegative. Stop only if every regime and
                # the pool already exceed a common ceiling axis.
                if step_i + 1 < len(study_bank):
                    early = any(all(sum(z[m] for z in rows) >
                                    STUDIES_PER_REGIME * CEILINGS[name][m]
                                    for name,rows in regime_scores.items())
                                for m in sc)
                    if early:
                        break''')
s=s.replace('if len(sc_list) == STUDIES_PER_REGIME and all_outputs_valid:', 'if (early or len(sc_list) == STUDIES_PER_REGIME) and all_outputs_valid:')
s=s.replace('float(np.mean([s[m] for s in sc_list]))','float(np.sum([s[m] for s in sc_list]) / STUDIES_PER_REGIME)')
s=s.replace('    regime_means = {}','''    if early:
        timings["studies_before_irrevocable_failure"] = sum(map(len, regime_scores.values()))
    regime_means = {}''')
s=s.replace('f"{val:.6f} <= {lim:.6f} (headroom {headroom_pct:+.2f}%)"', '("optimistic lower bound " if early else "") + f"{val:.6f} <= {lim:.6f} (headroom {headroom_pct:+.2f}%)"')
s=s.replace('{"value": val, "ceiling": lim, "headroom_pct":','{"lower_bound_only": early, "value": val, "ceiling": lim, "headroom_pct":')
s=s.replace('    all_passed = all(c["passed"]','    all_passed = not early and all(c["passed"]')
p.write_text(s)
p=Path('public.py')
s=Path('phase2/public.py').read_text().replace('32 independent studies','48 independent studies')
s=s.replace("p.write_text(s)",'''s=s.replace("otherwise.\\n\\n|Error|","""otherwise.

All errors are nonnegative. If, for the same metric in every regime, the
accumulated error sum already exceeds 48 times that regime's ceiling,
the verifier may end grading early with reward 0.0. Even perfect remaining
cases could not recover a pass. In this case reported scores are optimistic
lower bounds with zeros for the unprocessed cases. The repeat and integrity
checks still run on the processed portion. A pass requires all 192 studies.

|Error|""")
p.write_text(s)''')
p.write_text(s)
x=json.load(open('combined.json'))['metrics']
y=json.load(open('phase2/fresh.json'))['metrics']
for k in x:
    for m in x[k]:
        x[k][m]['value']=(2*x[k][m]['value']+y[k][m]['value'])/3
json.dump({'metrics':x},open('center.json','w'),indent=2)
