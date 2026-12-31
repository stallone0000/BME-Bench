from pathlib import Path
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
ctrl=a/'a-controls'
p=(root/'tasks'/a.name/'solution/solve.sh').read_text()
# Estimate a common time-varying lag and trail for the two banks,
# retaining their opposite serial directions and both flex components.
s=(p.replace('F*G*G,4*F','F*G*G,2*F').replace('.45,.6]', '.45,.42]')
    .replace('lower[-4*F:]','lower[-2*F:]').replace('c.reshape(F,4)','c.reshape(F,2)')
    .replace('resp = c','resp = np.tile(c,(1,2))')
    .replace('            val += regularize(c-', '            dc = dc[:,:2]+dc[:,2:]\n            val += regularize(c-')
    .replace('[.031,.03]*2','[.039,.038]'))
(ctrl/'strong_competent_baseline/run.sh').write_text(s)
# Full two-bank detector but static projection calibration.
s=p.replace('np.tile([2.,2.,.90,1.44]', 'np.tile([2.,2.,0.,0.]')
(ctrl/'decoupled_or_static/run.sh').write_text(s)
