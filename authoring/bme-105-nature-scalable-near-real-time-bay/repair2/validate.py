from workloads import REGIMES, ensemble
for r,name in enumerate(REGIMES):
    seq=ensemble(r)
    (d,n,g,t,m,f),probes,x,groups=next(seq)
    assert len(groups)==g and all(2<=len(z)==len(set(z)) and set(z)<=set(range(n)) for z in groups)
    assert len(x)==m and x==sorted(set(x)) and len(probes)==t and probes==sorted(probes)
    topologies=set()
    for j,(kind,state,s,y,p,dates,flags,flips) in enumerate(seq):
        topologies.add(tuple(p))
        if j==0: tips=dates[:n]
        assert dates[:n]==tips and len(p)==2*n-1 and p[-1]==-1 and not flags[-1] and not flips[-1]
        assert all(-10<=v<=15 for v in s+y) and all(abs(v)<=100000 for v in dates+x+probes)
        assert kind in (1,2) and state in (0,1) and len(s)==len(y)==m
        children=[[] for _ in p]
        hidden=set()
        for i in reversed(range(len(p)-1)):
            u=p[i]
            assert u>i
            children[u].append(i)
            if u in hidden: assert not flags[i]
            if u in hidden or flags[i]:
                hidden.add(i)
                assert not flips[i]
            path=[dates[u],*flips[i],dates[i]]
            assert len(flips[i])<=256 and path==sorted(set(path))
        assert not any(children[:n]) and all(len(z)==2 and (i in hidden or set(z)-hidden) for i,z in enumerate(children[n:],n))
    assert j+1==d
    print(name,d,n,len(topologies),f)
