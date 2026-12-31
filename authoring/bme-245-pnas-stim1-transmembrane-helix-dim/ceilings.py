"""Keep contract and grading limits synchronized."""
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
keys=['commitment','neighbor_diff','equilibrium','split_regret','reactive_coverage']
limits=[
 ('Pooled',(.0134,.00294,.0489,.249,.262)),
 ('Each acquisition with f > 0',(.0147,.00300,.0495,.254,.262)),
 ('Each acquisition with f < 0',(.01225,.00281,.0475,.254,.262)),
 ('Narrow barrier',(.0134,.003,.0485,.254,.245)),
 ('Competing channels',(.0134,.00295,.0485,.252,.26)),
 ('Anisotropic diffusion',(.0134,.00295,.0485,.252,.26)),
 ('Sparse exposure',(.0134,.00295,.0485,.252,.26)),
 ('Off-center shooting',(.0135,.00296,.0485,.248,.258)),
 ('Combined stress',(.0135,.00305,.0485,.25,.25)),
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
s=s[:start]+'''There are six acquisition regimes of 144 windows each. Three have positive archive intercept f and three negative. Each crosses the same six physical settings with 24 windows per setting. The settings consist of five individual physical stresses and one setting combining all five. '''+s[end:]
s=s[:s.index('The reference minimum allows zeros')]+'''The reference minimum allows zeros and uses no tolerance. Equal-cost sites are interchangeable because only the optimum value enters the score. Split regret is half the shortfall in expected split probability against that best feasible allocation, clipped at zero for numerical tolerance.

| Loss | Squared contribution of one window |
|---|---|
| Commitment | sum(e²) / size(I) |
| Neighbor differences | sum over {a,b} in E of (e_a−e_b)² / size(E) |
| Equilibrium | 0.5 sum((√μ−√π)²) |
| Split regret | max(0, C(s)−C*) |
| Reactive coverage | 0.5 sum((√s−√ρ)²) |

For each loss take the square root of the arithmetic mean of its squared contributions over the indicated windows. Apply the following maxima to all 864 windows together, then separately to each of the six acquisition regimes and each of the six physical groups. The first five physical groups each include all 144 windows with that single stress and all 144 with combined stress. The combined group contains only the 144 windows with all five stresses. No window occurs twice within any one score. Regimes of the same sign share limits but are scored separately. Individual 24-window intersections have no additional threshold.

| Group | Commitment | Neighbor differences | Equilibrium | Split regret | Reactive coverage |
|---|---:|---:|---:|---:|---:|
'''
for name,row in limits:
    s+='| '+name+' | '+' | '.join(map(str,row))+' |\n'
s+='''
All windows have equal weight. Neighbor differences are unscaled edge increments. Reactive coverage penalizes a proposal that collapses onto only a few high-yield points. Scores use exact hidden-process probabilities up to float64 numerical solution error, with no resampled endpoints. Limits are inclusive, with no rounding before comparison. Reward is 1.0 only if every pooled and per-group limit and every hard condition passes, otherwise 0.0.
'''
f.write_text(s)
