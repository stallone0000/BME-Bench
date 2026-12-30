from pathlib import Path
root=Path(__file__).resolve().parents[1]
task=root.parents[1]/'tasks'/root.name
s=(root/'dev/first_gate/inverse.py').read_text()
a=s.index('    both = []')
b=s.index('\n\ndef schedule',a)
s=s[:a]+'''    # Pack observations in state-major order and keep the working set
    # small enough for the two passes over each sum/difference.
    X,Y = (np.ascontiguousarray(z.transpose(1,0,2)) for z in (x,y))
    both = []
    for sign in (1.,-1.):
        out = np.empty((n,s,s))
        for i in range(0,n,64):
            z = slice(i,i+64)
            t = (X[:,None,z]+sign*Y[None,:,z]).reshape(s*s,-1,d)
            out[z] = np.einsum('bni,bni->nb',t @ inv,t).reshape(-1,s,s)
        both.append(.5*(out+base))
    return both
'''+s[b:]
a=s.index('        tr = logtr')
b=s.index('    return paths,prior',a)
s=s[:a]+'''        tables = []
        for j in range(t):
            same,opp = interaction(factors[j],factors[t])
            tables.append(np.concatenate((same,opp),1))
        new_paths = np.empty((n,width,t+1),dtype=int)
        new_prior,new_unary,new_links = np.empty((3,n,width))
        for i in range(0,n,64):
            z = slice(i,i+64)
            row = np.arange(len(paths[z]))[:,None]
            tr = logtr[t-1,paths[z,:,-1]]
            score = unary[z,:,None] + tr + factors[t][-1][z,None]
            cross = np.broadcast_to(links[z,:,None],score.shape).copy()
            for j,table in enumerate(tables):
                pair = paths[z,:,j]
                cross[:,:,:30] += table[z][row,pair]
                cross[:,:,30:] += table[z][row,(pair+30)%60]
            key = (score + (2/(t+1))*cross).reshape(len(row),-1)
            choice = np.argpartition(key,-width,axis=1)[:,-width:]
            src,dst = divmod(choice,s)
            new_paths[z,:,:t] = paths[z][row,src]
            new_paths[z,:,t] = dst
            new_prior[z] = prior[z][row,src]+tr[row,src,dst]
            new_unary[z] = score[row,src,dst]
            new_links[z] = cross[row,src,dst]
        paths,prior,unary,links = new_paths,new_prior,new_unary,new_links
'''+s[b:]
s=s.replace('    rows = np.arange(n)[:,None]\n    paths','    paths')
(task/'solution/inverse.py').write_text(s)
