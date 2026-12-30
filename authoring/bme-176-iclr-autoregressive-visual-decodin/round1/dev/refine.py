from pathlib import Path
root=Path.cwd()
task=root.parents[1]/'tasks'/root.name
p=task/'tests/verify.py'
s=(root/'dev/second_gate/tests/verify.py').read_text()
s=s.replace('COHORT_SEEDS = (932030, 53711271)','COHORT_SEEDS = (932030, 53711271, 38124079, 67634329)')
s=s[:s.index('    if N != 1280:')] + '''    if N < 1280:
        return draw_cohort(spec, N, COHORT_SEEDS[0])
    groups = [draw_cohort(spec, 640, seed) for seed in COHORT_SEEDS[:N//640]]
    p = groups[0][0]
    p["eeg"] = np.concatenate([g[0]["eeg"] for g in groups], axis=1)
    return p, np.concatenate([g[1] for g in groups]), np.concatenate([g[2] for g in groups])


''' + s[s.index('def draw_cohort'):]
s=s.replace('N = 1280\n        R, J, D', 'N = 2560 if rfam == "scatter_markov" else 1280\n        R, J, D').replace('N=1280 each','1280 groups, doubled for the high-scatter regime')
s=s.replace('scatter=0.53, snr=4.83','scatter=0.52, snr=4.90')
s=s.replace('early=.780, coord=.612, brier=.617, logloss=.608, contrast=.370, loc=.403','early=.785, coord=.622, brier=.626, logloss=.620, contrast=.379, loc=.412')
s=s.replace('early=.766, coord=.597, brier=.605, logloss=.584, contrast=.361, loc=.395','early=.768, coord=.601, brier=.612, logloss=.592, contrast=.367, loc=.400')
p.write_text(s)
(root/'fresh/verify.py').write_text(s.replace('(932030, 53711271, 38124079, 67634329)','(30231857, 75881049, 97635872, 15463587)'))
p=task/'environment/CONTRACT.md'
s=(root/'dev/second_gate/CONTRACT.md').read_text()
s=s.replace('1–1280','1–2560').replace('There are six regimes of 1280 independent groups each.', 'There are six regimes of independent groups. Five have 1280 groups each. One has 2560 groups. All regimes have the same weight.')
for a,b in zip(['766','780','597','612','605','617','584','608','361','370','395','403'],['768','785','601','622','612','626','592','620','367','379','400','412']):
    s=s.replace('0.'+a+'|','0.'+b+'|')
p.write_text(s)
