from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/adapter.inc'
s=Path('repair/v8.inc').read_text()
s=s.replace('    width = 1.', '    width = 1.03').replace('    w = .013/(1+(snr/2.8)**5)','    w = .010/(1+(snr/2.3)**6)').replace('(.55*prior+.45*ref)','(.80*prior+.20*ref)').replace('    ridge = np.diag([.15,.12,.20,.4,.35])','''    ridge = np.diag([1.,.25,.8,1.,1.5])''').replace('    levels = np.stack([myo, blood-myo, ext-myo, np.zeros_like(myo), np.zeros_like(myo)],axis=1)','''    distal = sample(image, initial[1,:,None]+np.arange(5,8)).mean(1)
    levels = np.stack([myo, blood-myo, ext-myo, np.zeros_like(myo), distal-ext],axis=1)''').replace('    target[:,0] = .6*target[:,0]+.4*np.median(myo)','''    target[:,0] = .6*target[:,0]+.4*np.median(myo)
    target[:,4] = .6*target[:,4]+.4*np.median(distal-ext)''').replace('ndtr((5.5-dy)/.8)','ndtr((6.5-dy)/.8)').replace('np.maximum(rad-initial[1,:,None]-2,0)/3','np.clip((rad-initial[1,:,None]-3)/3,0,1)').replace('.135 - .085*np.exp','.14 - .073*np.exp')
s=s.replace('    outer = anchor + .25*(prop-anchor) + .32*np.median(prop-anchor)','    outer = anchor + .25*(prop-anchor) + .55*np.median(prop-anchor)')
p.write_text(s)
Path('repair/v9.inc').write_text(s)
