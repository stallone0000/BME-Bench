from pathlib import Path
work=Path(__file__).resolve().parent
root=work.parents[2]
name=work.parent.name
s=(root/'easy-pool'/(name+'__round-0')/'solution/solve.sh').read_text()
s=s[:s.index('def register')] + (work/'pose.py').read_text() + (work/'axis.py').read_text()+'\n\n'+s[s.index('def blur'):]
s=s.replace("    r = c['plan'][...,None] + c['offset']", """    axis, dirs = detector(c)
    u = np.linspace(-1.,1.,len(c['plan']))
    def radius():
        xy = axis[:2]+u[:,None]*axis[2:]
        along = xy@dirs.T
        trans = xy[:,0,None]*dirs[:,1]-xy[:,1,None]*dirs[:,0]
        v = c['plan']-along
        return v+trans**2/(2*v)
    origin = radius()
    r = origin[...,None] + c['offset']""").replace("p = c['plan'][...,None]*f","p = origin[...,None]*f")
s=s.replace('for _ in range(5):','for _ in range(6):').replace('freq<1.92','freq<1.99')
s=s.replace('    rough = smooth_fill(case,edge,ok,.9)\n    raw = register(case,np.where(ok,edge,rough))','    raw,ok = register(case,edge,ok)')
s=s[:s.index('def regularize')] + (work/'regularize.py').read_text() + s[s.index('def recover'):]
(root/'tasks'/name/'solution/solve.sh').write_text(s)
s=s.replace('waves, columns = [], []','waves, columns, frequencies = [], [], []').replace('            for field in wave(freq[power.argmax()]):','            frequencies.append(freq[power.argmax()])\n            for field in wave(frequencies[-1]):')
s=s[:s.index('        out[k] = h')] + (work/'refine.py').read_text() + s[s.index('    return dict(c,hu=out)'):]
s=s.replace('    S /= np.linalg.norm(S)+1.e-10','''    # Pool neighbouring directions during the coarse search.
    S = S.reshape(4,a//4,4,-1).sum(2)
    coarse = dirs.reshape(-1,4,2).mean(1)
    S /= np.linalg.norm(S)+1.e-10''').replace('trial@dirs.T','trial@coarse.T').replace('v@dirs.T','v@coarse.T').replace('sum(2)@dirs','sum(2)@coarse')
(root/'tasks'/name/'solution/solve.sh').write_text(s)
