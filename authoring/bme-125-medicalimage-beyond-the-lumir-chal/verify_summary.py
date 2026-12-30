from summarize import *

runs=['dev1','dev2','fresh1','fresh2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for run in runs+controls:
    assert (out/run/'reward.txt').read_text().strip()==('1.0' if run in runs else '0.0')
for run in ('dev','fresh'):
    rows=read(run+'1')
    assert rows[:-1]==read(run+'2')[:-1]
    for j,n in enumerate(names):
        pool=rows[13]['errors'][n]/limits[j][0]
        worst=max(r['errors'][n] for r in rows[1:13])/limits[j][1]
        assert max(pool,worst)<=.85,(run,n,pool,worst)
    assert min(r['min_det'] for r in rows[1:13])>0
strong=read(controls[-1])
assert sum(len(r.get('failed_axes',[]))>=2 for r in strong[1:13])>=4
summary(runs+controls)
print("""
Both repetitions of each suite have identical operator, case and pool records, including minimum determinants. Peak memory is measured independently. The table counts the operator gate, 12 pair gates, the pool and memory. All four control rewards are zero.

## Error margins

Margin is 100 × (1 − error / limit). Case columns show the largest error among the 12 pairs and its zero-based index. Every other pair has at least that margin.
""")
for run in ('dev1','fresh1'):
    table(run)
print("""
## Controls

The untouched starter fails the spatial checks. The standalone application builds its own corrected geometry and runs registration in a separate module, leaving the imported starter untouched. The static control repairs the sampler and fits a global mask translation. The strong solver uses three resolutions, locally standardized intensity and mask channels, integrated midpoint warps, normalized symmetric gradient forces, Gaussian update and field smoothing, and a determinant safeguard.

| Control | Operator | Pool failures | Pairs with at least two failed axes |
|---|---|---|---:|""")
for run in controls:
    rows=read(run)
    print(f'| {run} | {rows[0]["passed"]} | {", ".join(rows[13]["failed_axes"])} | {sum(len(r["failed_axes"])>=2 for r in rows[1:13])} |')
print('\n| Pair | Family | Strong control failed axes |\n|---:|---|---|')
for r in strong[1:13]:
    print(f'| {r["name"]} | {r["family"]} | {", ".join(r["failed_axes"])} |')
