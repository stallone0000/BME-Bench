from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/adapter.inc'
s=Path('repair/v8.inc').read_text().replace('    width = 1.', '    width = 1.02').replace('    w = .013/(1+(snr/2.8)**5)','    w = .009/(1+(snr/2.45)**6)').replace('(.55*prior+.45*ref)','(.74*prior+.26*ref)').replace('    ridge = np.diag([.15,.12,.20,.4,.35])','    ridge = np.diag([.45,.3,.8,.6,1.])').replace('    levels = np.stack([myo, blood-myo, ext-myo, np.zeros_like(myo), np.zeros_like(myo)],axis=1)','''    distal = sample(image, initial[1,:,None]+np.arange(5,8)).mean(1)
    levels = np.stack([myo, blood-myo, ext-myo, np.zeros_like(myo), distal-ext],axis=1)''').replace('    target[:,0] = .6*target[:,0]+.4*np.median(myo)','''    target[:,0] = .55*target[:,0]+.45*np.median(myo)
    target[:,4] = .4*target[:,4]+.6*np.median(distal-ext)''').replace('ndtr((5.5-dy)/.8)','ndtr((5-dy)/.8)').replace('.135 - .085*np.exp','.135 - .08*np.exp').replace('    outer = anchor + .25*(prop-anchor) + .32*np.median(prop-anchor)','    outer = anchor + .25*(prop-anchor) + .4*np.median(prop-anchor)').replace('    b = outer + smooth(bi-outer, vi+.012, 22, .35)','    b = outer + smooth((bi-outer)*vi/(vi+.08), vi+.08, 22, .35)')
p.write_text(s)
Path('repair/v10.inc').write_text(s)
