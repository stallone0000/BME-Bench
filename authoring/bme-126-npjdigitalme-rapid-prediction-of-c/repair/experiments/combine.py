from pathlib import Path
p=Path('../../..')/'tasks'/Path.cwd().parent.name/'solution/fit.inc'
s=Path('adaptive.inc').read_text()
s=s.replace('    p /= p.sum(1,keepdims=True)','''    if classify == "score":
        return np.log(p.sum(1)).sum()
    p /= p.sum(1,keepdims=True)''')
s=s.replace('    s = refine(wave,np.r_[f,c[\'probes\']],s,[2,1.5,1.1,.9,.7,.6,.55,.5,.5]+[.42]*5)', '''    ids = np.r_[f,c['probes']]
    # A poor probe-only solution can persist when an entire territory
    # is assigned to clutter. Independently initialize from all beats.
    warm = refine(wave,ids,s,[2,1.5,1.1,.9,.7,.6])
    cold = refine(wave,ids,np.ones(6),[12]*5+[4,3,2.5,2,1.5,1.1,.9,.7,.6])

    def evidence(u):
        r = c['picks'] - wave.obs(u,ids)[:,:,None]
        return match(r,.55,np.clip(.5+r.mean()/22,.16,.84),"score")

    s = refine(wave,ids,max([warm,cold], key=evidence),[.55,.5,.5,.44,.44,.42,.42,.42])''')
s=s.replace('    w = a.sum(2)','''    if scale <= .42:
        # Offsets close to a clutter support boundary constrain timing too.
        target = delta - np.sign(delta)*np.clip(mag,4,27)
        edge = p[:,:,None,None]*(1-ratio/z[:,:,:,None])*(clash > 0)
        edge *= (scale/soft)**2
        w = a.sum(2)+edge.sum((1,3))
        total = (a*r).sum(2)+(edge*(grid[None,:,None,None]+target)).sum((1,3))
        return total/np.maximum(w,1e-12),w
    w = a.sum(2)''').replace('soft = max(.65,scale)','soft = .24 if scale <= .42 else max(.65,scale)').replace('max(.45,scale*.65)','(.22 if scale <= .42 else max(.45,scale*.65))')
p.write_text(s)
