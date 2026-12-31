from pathlib import Path
w=Path(__file__).resolve().parent
s=(w/'base0.py').read_text()
s=s[:s.index('def register')]+(w/'pose.py').read_text()+(w/'axis.py').read_text()+'\n\n'+s[s.index('def blur'):]
s=s.replace("    r = c['plan'][...,None]+c['offset']", """    axis, dirs = detector(c)
    u = np.linspace(-1.,1.,len(c['plan']))
    xy = axis[:2]+u[:,None]*axis[2:]
    s = c['plan'][...,None]+c['offset']
    r = np.hypot(s*dirs[:,0,None]-xy[:,0,None,None],s*dirs[:,1,None]-xy[:,1,None,None])""")
s=s.replace('    # Remap with provisional values across holes to avoid boundary bias.\n    rough = smooth_fill(case,edge,ok,.93)\n    raw = register(case,np.where(ok,edge,rough))\n    return case[\'plan\']+smooth_fill(case,raw,ok,.98)',"""    raw, ok = register(case,edge,ok)
    history = case['history']
    base = smooth_fill(case,raw,ok,1.)
    if len(history):
        prior = history[-1:]-case['plan']
        filled = prior + smooth_fill(case,raw-prior,ok,1.25)
        base = np.where(ok, .7*base+.3*filled,filled)
    return case['plan']+base""")
(w.parent/'a-controls/strong_competent_baseline.py').write_text(s)
