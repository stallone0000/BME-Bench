from pathlib import Path
import ast
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
t=root/'tasks'/a.name
src=root/'easy-pool'/(a.name+'__round-1')/'environment/CONTRACT.md'
s=src.read_text().replace('There is no online time index, history, calibration cohort or access to other subjects\' results.', 'Subjects share no history or calibration data.').replace('All three evaluation calls must accept the same baseline arrays and a list of two weight arrays.', 'The pipeline invokes registration exactly once and evaluation exactly three times, each time with the same baseline arrays and a list of two weight arrays.').replace('between 28 and 34 inclusive, spacing between 3 and 6 mm inclusive.', 'between 28 and 32 inclusive with spacing between 3.4 and 5.4 mm inclusive. Direct evaluator checks and smoke may use smaller arrays and other positive spacings.').replace('No external processes or network access during verification.', 'No external processes or network access during verification, including imports.').replace('The preliminary affine maps', 'Call signature is \u0060pipeline.evaluate(pre, post, spacing, parameters, centre, baseline, follow, brain, scores)\u0060. The preliminary affine maps')
s=s[:s.index('### Follow-up acquisition')]+(a/'r2/acquisition.md').read_text()+s[s.index('## Targets'):]
s=s.replace('The grader also exercises', 'Core and brain arguments are Boolean. The grader also exercises').replace('All twenty ceilings apply.', 'All twenty-five ceilings apply. Each regime has its own limits, including the compound regime where all artifacts can coexist.')
m={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse((t/'tests/b_metrics.py').read_text()).body if isinstance(x,ast.Assign)}
table='''| Scope | Displacement (mm) | Target displacement (mm) | Log volume change | Shape strain | Two-way transport |
|---|---:|---:|---:|---:|---:|
'''
for name,values in m['CEILINGS'].items():
    table+='| '+name+' | '+' | '.join(map(str, values.values()))+' |\n'
s=s[:s.index('| Scope |')]+table+s[s.index('\nUse the baseline brain'):]
s=s[:s.index('4. Recurrence transport')]+'''4. Shape strain uses the trace-free part of Green–Lagrange strain. With F = I + Du and C = FᵀF, let S(u) = (C − tr(C) I / 3) / 2. Measure the two-direction RMS of S(u)−S(u*) using the squared Frobenius norm (sum of all nine squared entries).
5. Two-way transport is the mean of eight relative L1 errors. Four grids are the two R and two M above. For the other four, transport each of the two reference plans into follow-up space. Sample the plan with g for occupancy U and deposit unit plan voxels with f for volume V, using exactly the same clamping and weights. For each grid W the error is sum(abs(W−W*))/sum(W*) on the full grid. W* uses truth fields with the same masks and rules. These reverse audits are computed by the grader. Return only the pipeline outputs specified above.

For each plan P and recurrence indicator H the two ways of counting the same intersection must agree to 1e-9 absolute in voxel units. The verifier checks sum(P M) = sum(H U) and sum(P R) = sum(H V) using the submitted fields.

'''+s[s.index('**Every pair**'):]
s=s.replace('at most 25 mm',f"at most {m['SAFEGUARD_MAX_DISP_MM']} mm").replace('between 0.45 and 2.25',f"between {m['SAFEGUARD_J_MIN']} and {m['SAFEGUARD_J_MAX']}").replace('at most 0.045 mm',f"at most {m['SAFEGUARD_ROUND_TRIP_MM']} mm").replace('at most 0.045 across',f"at most {m['SAFEGUARD_MAX_COV_ERR']} across")
(t/'environment/CONTRACT.md').write_text(s)
