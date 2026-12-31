from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/adapter.inc'
s=Path('repair/v4.inc').read_text()
s=s.replace('[.2,.15,.25,1.,1.]','[.035,.03,.04,.46,1.]').replace('ndtr((dx+10)/2) * ndtr((6-dy)/.85)','ndtr((dx+8)/2) * ndtr((4.-dy)/.7)').replace('    width = 1.', '    width = 1.05').replace('    for _ in range(3):','''    # Intracavitary signal loss near the border relative to deep blood
    # reduces edge reliability. Use coherent angular evidence.
    inward = sample(image, initial[0,:,None]-np.arange(2,5)).mean(1)
    deep = sample(image, initial[0,:,None]-np.arange(6,11)).mean(1)
    drop = gaussian_filter1d(deep-inward,1,mode='wrap')
    pap = 1/(1+(np.maximum(drop,0)/.10)**3)
    for _ in range(3):''').replace('H *= confidence[:,None,None]\n        g *= confidence','''H[:,0,0] *= pap
        H[:,0,1] *= pap
        H[:,1,0] *= pap
        g[0] *= pap
        H *= confidence[:,None,None]
        g *= confidence''').replace('.009/(1+','.012/(1+')
p.write_text(s)
Path('repair/v5.inc').write_text(s)
