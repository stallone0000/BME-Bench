def plan(c):
    choice=[]
    angles=[]
    switches=[]
    for opts in c['windows']:
        pick=min(range(len(opts)),key=lambda j: (len(opts[j][1]),sum(c['mu'][opts[j][0]:opts[j][0]+len(opts[j][1])])))
        choice.append(pick)
        a,r=opts[pick]
        if angles:
            switches.append(c['up'])
        angles.extend(range(a,a+len(r)))
        switches.extend([c['down']]*(len(r)-1))
    irr=(.005*c['mu']+.002*(c['spots']-1))[angles].tolist()
    gaps=[(b-a)*c['pitch'] for a,b in zip(angles,angles[1:])]
    _,v=fastest(irr,switches,gaps,c['window'],c['machine'],16)
    return dict(choice=choice,trim=[0]*len(v),speed=[round(x*15/c['machine']['v_max']) for x in v])
