from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
s=(t/'solution/solve.sh').read_text()
old=(a.parents[1]/'easy-pool'/(a.name+'__round-0')/'solution/solve.sh').read_text()
def put(mode,data):
    (a/'a-controls'/mode/'run.sh').write_text(data)
put('decoupled_or_static',s[:s.index('        # A row')] + (a/'r1/previous/a-controls/decoupled_or_static').read_text() + old[old.rindex("''')"):])
put('standalone_bypass',s[:s.index('        z0, z1')] + """        return th.lerp(start[:,None], finish[:,None], th.linspace(0.,1.,levels)[None,:,None])
''')
install('diffusion.py','''
        return codes
''','''
""" + s[s.index('        # A row'):])
strong=s.replace('                w,z = norm[t]\n                return (l', '''                # Collapse the residue and upstream routing into a local likelihood.
                # Independently propagate unobserved mode and activity to the inlet.
                prior = a['prior'][sl]
                flow = a['initial']
                for prev in range(t):
                    prior = th.einsum("bci,cij->bcj",prior,a['step'][prev])
                    flow = flow @ a['switch'][prev]
                old = prior.reshape(B,3,11,2).sum(2)
                route = flow[:,None] * a['switch'][t]
                route = route/route.sum(0,keepdim=True).clamp_min(1e-30)
                local = th.einsum("brmnhk,bmh,mn->brnk", l,old,route)
                l = local[:,:,None,:,None,:].expand_as(l)
                w,z = norm[t]
                return (l''')
assert strong!=s
put('strong_competent_baseline',strong)
