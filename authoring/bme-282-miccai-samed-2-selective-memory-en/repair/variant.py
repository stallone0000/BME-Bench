from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/adapter.inc'
s=Path('repair/v3.inc').read_text()
s=s.replace('    slope = r0/r1','    slope = (inner+r0)/(2*r1 + (inner-r0)*r0/r1)').replace('    ratio = ref[0]/ref[1]','    ratio = (initial[0]+ref[0])/(initial[1]+ref[1])')
s=s.replace('    outer = anchor + .35*(prop-anchor) + .40*np.median(prop-anchor)','    outer = anchor + .25*(prop-anchor) + .32*np.median(prop-anchor)').replace('outer, .014, 1.9','outer, .014, 1.45')
s=s.replace('    w = .003/(1+(np.mean(abs(target[:,2]))/.27)**4)','    w = .009/(1+(np.mean(abs(target[:,2]))/.24)**4)').replace('bulk@(z-prior)','bulk@(z-(.4*prior+.6*ref))')
s=s.replace('.006*(I-1/48)', '.004*(I-1/48)').replace('    ridge = np.diag([2., 1., .45, 2.])','    ridge = np.diag([.2,.15,.25,1.,1.])').replace('ext-myo, np.zeros_like(myo)','ext-myo, np.zeros_like(myo), np.zeros_like(myo)').replace('ndtr((dx+9)/2) * ndtr((3.5-dy)/.65)','ndtr((dx+10)/2) * ndtr((6-dy)/.85)').replace('ndtr(dy), dx/10','ndtr(dy), dx/10, np.maximum(dy-1.5,0)/3').replace('err/.13','err/.14')
s=s.replace('        H = Jt@J','        H = Jt@J').replace('        g += temporal', '''        # Downweight rays where intraluminal tissue obscures the boundary.
        support = np.sum(weight,1)/np.sum(window,1)
        confidence = np.clip((support-.45)/.4, .05, 1.)**2
        H *= confidence[:,None,None]
        g *= confidence
        g += temporal''')
p.write_text(s)
Path('repair/v4.inc').write_text(s)
