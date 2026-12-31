from pathlib import Path
import sys
t=Path(sys.argv[1])
s=(t.parents[1]/'easy-pool'/(t.name+'__round-1')/'solution/solve.sh').read_text()
s=s.replace('    return np.column_stack([np.ones','    ecc = (w-h)/(w+h)\n    u,v = ecc*np.cos(2*t),ecc*np.sin(2*t)\n    return np.column_stack([np.ones')
s=s.replace('np.tanh(x*3)-side]', 'np.tanh(x*3)-side, u,v,side*u,side*v,side*z]').replace('.5,.3,.12]', '.5,.3,.12,.05,.05,.05,.05,.15]').replace('A[:,12],','A[:,12],A[:,7],')
s=s[:s.index('def register')]+Path('motion.py').read_text()+s[s.index('\n_cache = None'):]
s=s.replace(', register',', separate').replace('register(images,prior)','separate(images,prior)').replace('current,ghost,gain =','current,ghost,gain,stroke =').replace('prior,ghost,gain))','prior,ghost,gain,stroke))').replace('ref, coefficient, gain):','ref, coefficient, gain, stroke):\n    groups = gain.copy()\n    gain = np.repeat(gain,4)\n    coefficient = np.repeat(coefficient,4)\n    sx,sy = stroke.T[:,:,None]')
s=s.replace('max(.22,abs(coefficient)/.78)','np.maximum(.22,abs(coefficient)/.75)')
s=s.replace('    for it in range(8):','''    def pair(f):
        a = f.copy()
        a[:,:2] += stroke
        val = render(a)
        a[:,:2] -= 2*stroke
        return (val+render(a))*.5

    for it in range(7):''').replace('maps = render(p[:,:6])','maps = pair(p[:,:6])')
s=s.replace('        curr,J = template(p[:,:6],x,y,True)','''        c1,j1 = template(p[:,:6],x-sx,y-sy,True)
        c2,j2 = template(p[:,:6],x+sx,y+sy,True)
        curr,J = (c1+c2)*.5,(j1+j2)*.5''')
s=s.replace('1.12,1.12,.14,.14,.18,.23','1.06,1.06,.125,.125,.135,.19').replace('1.65*sig','2.*sig').replace('10*(amp-.53)-.24','8.2*(amp-.49)-.25')
s=s[:s.index('    use = (prob')]+'''    for group in np.unique(groups):
        ix = gain==group
        use = (prob>.76)&(amp<1.65)&ix
        if use.sum()>8:
            gain[ix] *= (1+.6*(np.median(amp[use])-1)).clip(.91,1.09)
''' +s[s.index('    p[:,5] /= gain'):]
s=s.replace('import numpy as np\nfrom scipy.ndimage','import numpy as np\nfrom threadpoolctl import threadpool_limits\nfrom scipy.ndimage').replace('Y, X =','_blas = threadpool_limits(limits=1, user_api="blas")\nY, X =')
(t/'solution/solve.sh').write_text(s)
