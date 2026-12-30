from pathlib import Path
a=Path(__file__).resolve().parent
src=a.parents[1]/'tasks'/a.name/'solution'
s=(src/'preprocess.py').read_text()
m=(src/'model.py').read_text()
c=a/'a-controls'
strong=s[:s.index('def restore(')]+(a/'r1/wiener').read_text()
strong=strong[:strong.index('def describe(')]+strong[strong.index('def power('):]
simple=s[:s.index('def estimate(')]+'''def estimate(wrist,aligned,noise):
    # Fit motion-independent pickup with the same timebase and knots.
    y=fit(wrist,aligned,noise,2,7)
    return y,np.zeros_like(y),np.ones_like(y[:,:,:1])


'''+s[s.index('def restore('):]
for name,data in [('strong_competent_baseline',strong),('decoupled_or_static',simple)]:
    (c/name/'preprocess.py').write_text(data)
    (c/name/'model.py').write_text(m)
# Fully integrated numeric outputs using an independent module. All monitor
# outputs are valid, but none of the three required repair points are used.
(c/'standalone_bypass'/'estimate.py').write_text(s)
(c/'standalone_bypass'/'model.py').write_text(m.replace('import preprocess','import estimate').replace('preprocess.','estimate.'))
