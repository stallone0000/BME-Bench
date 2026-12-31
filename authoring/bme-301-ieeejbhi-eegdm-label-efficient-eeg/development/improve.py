from pathlib import Path
import sys
s=Path("initial.sh").read_text()
s=s.replace('(jump/47)**6+(power/340)**3','(jump/100)**6+(power/590)**2').replace('1+(err/18)**2','1+(err/22)**2')
s=s.replace('[.05,.05,.025]','[.056,.056,.04]')
s=s.replace('    idx = scores.argmax(1)', '''    # A modest scale prior for each source, informed by its large events.
    best = scores.argmax(1)
    use = scores.max(1)>37
    scales = np.log(np.geomspace(.59,1.64,15)).repeat(4)
    mu = np.median(scales[best[use]]) if use.any() else 0.
    prior = -.5*((scales-mu)/.215)**2
    idx = scores.argmax(1)''')
s=s[:s.index('    indices = idx')]+'''    scores = scores.reshape(*values.shape,-1)
    out = np.zeros((len(values),1120))
    slow = np.clip((np.arange(124)-43)/9.,0,1)*wave
    ds = slow.reshape(-1,31,4).mean(-1)
    ds[:,1:] -= .76*ds[:,:-1].copy()
    for row,trace in enumerate(chosen):
        for t in find_peaks(trace,height=20,distance=14)[0]:
            seg = patches[row,t]
            proj = trace[t]/(np.linalg.norm(seg[7:18])+1e-6)
            if proj<.46:
                continue
            # Marginalize sample phase and dilation. Allow the slower deflection
            # to vary in amplitude with stronger shrinkage than the spike.
            logits = scores[row,t-1:t+2].clip(0)**2/(2*6.3**2)+prior
            posterior = np.exp(logits-logits.max())
            posterior /= posterior.sum()
            a = scores[row,t-1:t+2]/norms
            amp = (a*posterior).sum()
            conf = np.clip((trace[t]-18.)/13,0,1)*np.clip((amp-15)/10,0,1)
            for pos,weight,mag in zip(range(t-1,t+2),posterior,a):
                if weight.sum()<.001:
                    continue
                mag = np.minimum(103.,mag*1.01)
                residual = patches[row,pos]-mag[:,None]*norms[:,None]*templates
                corr = (residual*ds).sum(1)/((ds**2).sum(1)+.31)
                fit = (weight*mag)@wave+(weight*corr)@slow
                out[row,pos*4:pos*4+124] += conf*fit
    return out[:,40:1040]
''' + s[s.index('\n\ndef reconstruct'):]
Path(sys.argv[1]).write_text(s)
