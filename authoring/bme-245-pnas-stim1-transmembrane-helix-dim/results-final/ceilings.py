"""Keep contract and grading limits synchronized."""
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
keys=['commitment','neighbor_diff','equilibrium','split_regret','reactive_coverage']
limits=[
 ('Pooled',(.0133,.00294,.0489,.249,.262)),
 ('Each acquisition with f > 0',(.0147,.00300,.0505,.254,.262)),
 ('Each acquisition with f < 0',(.0122,.00281,.0475,.254,.262)),
 ('Narrow barrier',(.0135,.00299,.049,.254,.245)),
 ('Competing channels',(.0135,.00290,.051,.254,.27)),
 ('Anisotropic diffusion',(.0135,.00290,.048,.254,.27)),
 ('Sparse exposure',(.0135,.00294,.049,.254,.27)),
 ('Off-center shooting',(.0135,.00285,.049,.245,.265)),
 ('Combined stress',(.0135,.00304,.049,.254,.25)),
]
f=task/'tests/run_verifier.py'
s=f.read_text()
block=''
for label,(_,row) in zip(['POOLED','FPOS','FNEG'],limits):
    block+='LIMITS_'+label+' = {\n'+''.join(f'    "{k}": {v},\n' for k,v in zip(keys,row))+'}\n'
block+='\n# In setting_id order, with the metric order defined by LIMITS_POOLED.\nPHYSICAL_LIMITS = {\n'
for name,row in limits[3:]:
    key=name.lower().replace(' ','_').replace('-','_')
    block+=f'    "{key}": dict(zip(LIMITS_POOLED, {row}, strict=True)),\n'
block+='}\n\n\n'
f.write_text(s[:s.index('LIMITS_POOLED =')] + block+s[s.index('def run_child_monitored'):])
f=task/'environment/CONTRACT.md'
s=f.read_text()
start=s.index('There are six acquisition regimes')
end=s.index('A separate interface probe',start)
s=s[:start]+'''There are six acquisition regimes of 144 windows each. Three have positive archive intercept f and three negative. Each crosses the same six physical settings with 24 windows per setting. Thus every window belongs to exactly one acquisition group and one physical group. Each physical group also has 144 windows. '''+s[end:]
s=s[:s.index('The reference minimum allows zeros')]+'''The reference minimum allows zeros and uses no tolerance. Equal-cost sites are interchangeable because only the optimum value enters the score. Split regret is half the shortfall in expected split probability against that best feasible allocation, clipped at zero for numerical tolerance.

| Loss | Squared contribution of one window |
|---|---|
| Commitment | sum(e²) / size(I) |
| Neighbor differences | sum over {a,b} in E of (e_a−e_b)² / size(E) |
| Equilibrium | 0.5 sum((√μ−√π)²) |
| Split regret | max(0, C(s)−C*) |
| Reactive coverage | 0.5 sum((√s−√ρ)²) |

For each loss take the square root of the arithmetic mean of its squared contributions over the indicated windows. Apply the following maxima to all 864 windows together, then separately to each of the six acquisition regimes and each of the six physical settings. Regimes of the same sign share limits but are scored separately. Individual 24-window intersections have no additional threshold.

| Group | Commitment | Neighbor differences | Equilibrium | Split regret | Reactive coverage |
|---|---:|---:|---:|---:|---:|
'''
for name,row in limits:
    s+='| '+name+' | '+' | '.join(map(str,row))+' |\n'
s+='''
All windows have equal weight. Neighbor differences are unscaled edge increments. Reactive coverage penalizes a proposal that collapses onto only a few high-yield points. Scores use exact hidden-process probabilities up to float64 numerical solution error, with no resampled endpoints. Limits are inclusive, with no rounding before comparison. Reward is 1.0 only if every pooled and per-group limit and every hard condition passes, otherwise 0.0.
'''
f.write_text(s)
