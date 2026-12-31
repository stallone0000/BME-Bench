import sys
from pathlib import Path
s=Path('v2.sh').read_text().replace('jump/100','jump/91').replace('power/590','power/850').replace('err/22','err/26').replace('[.056,.056,.04]','[.025,.025,.035]').replace('mag*1.01','mag*1.047').replace('6.3**2','5.3**2')
s=s.replace('prior = -.5*((scales-mu)/.215)**2','prior = -.5*((scales-mu)/.18)**2')
s=s.replace('    out = np.zeros', '''    # Re-estimate the scale statistics of this recording from salient events.
    ii,jj = np.where((chosen==maximum_filter1d(chosen,17,axis=1)) & (chosen>40))
    if len(ii)>6:
        idx0 = scores[ii,jj].argmax(1)
        mu = scales[idx0].mean()
        prior = -.5*((scales-mu)/.18)**2
    out = np.zeros''')
s=s.replace('    ds = slow', '''    shift = -np.gradient(slow,axis=1)
    dt = shift.reshape(-1,31,4).mean(-1)
    dt[:,1:] -= .76*dt[:,:-1].copy()
    ds = slow''')
s=s.replace('corr = (residual*ds).sum(1)/((ds**2).sum(1)+.31)','''corr = (residual*ds).sum(1)/((ds**2).sum(1)+.19)
                delay = (residual*dt).sum(1)/((dt**2).sum(1)+.0028)''').replace('@slow\n','@slow+(weight*delay)@shift\n')
s=s.replace('    return out[:,40:1040]', '''    return out[:,40:1040]''')
Path(sys.argv[1]).write_text(s)
