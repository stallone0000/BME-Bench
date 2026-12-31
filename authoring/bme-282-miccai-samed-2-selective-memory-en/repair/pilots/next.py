from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/adapter.inc'
s=Path('repair/v5.inc').read_text()
s=s.replace('    width = 1.05','''    width = 1.
    # Denoise along registered angular neighborhoods before profiling.
    image = gaussian_filter1d(image, .62, axis=0, mode='wrap')''').replace('    w = .012/(1+(np.mean(abs(target[:,2]))/.24)**4)','    w = .004/(1+(np.mean(abs(target[:,2]))/.24)**4)').replace('(.4*prior+.6*ref)','(.65*prior+.35*ref)').replace('    pap = 1/(1+(np.maximum(drop,0)/.10)**3)','    pap = 1/(1+(np.maximum(drop,0)/.075)**3)').replace('ndtr((dx+8)/2) * ndtr((4.-dy)/.7)','ndtr((dx+8)/2) * ndtr((5.5-dy)/.8)').replace('[.035,.03,.04,.46,1.]','[.15,.12,.25,.4,.3]').replace('weight = window/(1+(err/.14)**2)','''scale = .13 - .067*ndtr(-dx)*(err<0)
                weight = window/(1+(err/scale)**2)''').replace('np.maximum(dy-1.5,0)/3','np.maximum(rad-initial[1,:,None]-2,0)/3').replace('    inner = r0 + smooth(ai-r0, wi+.012, 6, .14)','    inner = r0 + smooth(ai-r0, wi+.012, 12, .14)').replace('    levels =','    levels =')
s=s.replace('    vel =','    vel =')
p.write_text(s)
Path('repair/v6.inc').write_text(s)
