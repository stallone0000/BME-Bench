from pathlib import Path
p=Path('../../..')/'tasks'/Path.cwd().parent.name/'solution/fit.inc'
s=Path('spatial.inc').read_text().replace('scale/5','scale/6').replace('[.43]*4','[.42]*5')
s=s.replace('        step =', '''        if scale <= .9:
            # Regularize poorly observed fast tissue. A weak upper-tail
            # penalty is applied only to the final joint inverse problem.
            d = slow**-2
            slope = 2*d/slow
            lam = (scale/.24)**2
            H += np.diag(lam*slope**2)
            g += lam*slope*(d-1)
        step =''').replace('if scale <= .9:\n            # Regularize','if len(ids) == 3 and scale <= .9:\n            # Regularize')
p.write_text(s)
