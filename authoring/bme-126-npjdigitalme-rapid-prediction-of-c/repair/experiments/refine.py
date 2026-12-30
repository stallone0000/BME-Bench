from pathlib import Path
p=Path('../../..')/'tasks'/Path.cwd().parent.name/'solution/fit.inc'
s=Path('spatial.inc').read_text().replace('scale/5','scale/7').replace('[.43]*4','[.44]*6')
s=s.replace('    w = a.sum(2)','''    if scale <= .5:
        # Clutter near a support boundary also constrains interbeat timing.
        # Approximate its uniform density with soft Gaussian tails.
        sign = np.sign(delta)
        target = delta - sign*np.clip(mag,4,27)
        outside = (clash > 0)
        edge = (p[:,:,None,None]*(1-ratio/z[:,:,:,None])*outside)
        edge *= (scale/soft)**2
        w = a.sum(2)+edge.sum((1,3))
        total = (a*r).sum(2)+(edge*(grid[None,:,None,None]+target)).sum((1,3))
        return total/np.maximum(w,1e-12),w
    w = a.sum(2)''').replace('soft = max(.65,scale)','soft = .24 if scale <= .5 else max(.65,scale)').replace('max(.45,scale*.65)','(.22 if scale <= .5 else max(.45,scale*.65))')
p.write_text(s)
