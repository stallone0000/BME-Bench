from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]
d=root/'tasks'/a.name
s=(root/'easy-pool'/(a.name+'__round-0')/'solution/solve.sh').read_text()
s=s[:s.index('        def match')] + '''        # Compare every possible within-strip pair, on the full tissue overlap.
        from itertools import permutations
        from scipy.special import logsumexp
        width = 4 if n > 1 else 1
        strips = n // width
        index = np.arange(n).reshape(strips,width)
        left = np.repeat(index,width,axis=1).ravel()
        right = np.tile(index,(1,width)).ravel()
        def match(i,j):
            a,p,x=[v[left].astype('f') for v in features[i]]
            b,q,y=[v[right].transpose(0,2,1).astype('f') for v in features[j]]
            sim=.82*np.log(.02+.98*k*(a@b))+.25*np.log(.04+.96*k*(p@q))
            rho=.40 if i==0 else .60
            g=(rho*x*y-.5*rho*rho*(x*x+y*y))/(1-rho*rho)-.5*np.log(1-rho*rho)
            sim+=np.log(.14+.86*np.exp(g))
            moves=lut[anchor] if i==0 else lut
            values=np.pad(sim,((0,0),(0,0),(1,0)))[:,np.arange(h*w),moves].sum(-1)
            return values.reshape(strips,width,width,-1)

        base=[match(0,j) for j in range(1,4)]
        rel={(i,j):match(i+1,j+1) for i in range(3) for j in range(i+1,3)}
        orders=np.array(list(permutations(range(width))))
        singles=[logsumexp(.94*b,axis=-1) for b in base]
        direct=[s[:,np.arange(width),orders].sum(-1) for s in singles]
        groups=np.arange(strips)[:,None]
''' + 'REPLACE' + '''
        # Gather each chosen observation exactly once, in anchor order.
        labels=[index]+[width*groups+orders[o] for o in choices]
        slots=[v%width for v in labels]
        source=np.stack(labels[1:],axis=-1).reshape(n,3)
        link=(source-np.arange(n)[:,None])%width
        unary=np.stack([b[groups,slots[0],slots[j+1]].reshape(n,72) for j,b in enumerate(base)])
        pair={(i,j):b[groups,slots[i+1],slots[j+1]].reshape(n,-1)[:,relation]
              for (i,j),b in rel.items()}
''' +s[s.index('        # Joint posterior'):]
s=s.replace('flat(scans[j+1][0])','flat(scans[j+1][0][source[:,j]])').replace('return p,e,marginal.argmax(-1).T','return p,e,72*link+marginal.argmax(-1).T')
strong=s.replace('REPLACE','''        # Exact independent linear assignments with pose marginalized.
        choices=[v.argmax(1) for v in direct]''')
oracle=s.replace('REPLACE','''        # Marginal evidence for each triangle of two RNA views and the anchor.
        # Contract the two pose distributions through the relative-pose potential.
        # Shared translation support matters even for cells outside the anchor.
        weights=[softmax(.94*b,axis=-1) for b in base]
        cross={}
        for (i,j),r in rel.items():
            r=.92*r
            offset=r.max(-1)
            kernel=np.exp(r-offset[...,None])[...,relation]
            x=weights[i].transpose(0,2,1,3)[:,:,None]
            y=weights[j].transpose(0,2,1,3)[:,None,:]
            tri=np.log(((x@kernel)*y).sum(-1)+1e-30)+offset[...,None]
            cross[i,j]=tri[:,orders[:,None,:],orders[None,:,:],np.arange(width)].sum(-1)
        # Maximize over all three cycle permutations subject to exclusivity.
        energy=direct[0][:,:,None,None]+direct[1][:,None,:,None]+direct[2][:,None,None,:]
        energy+=.83*(cross[0,1][:,:,:,None]+cross[0,2][:,:,None,:]+cross[1,2][:,None,:,:])
        choices=np.unravel_index(energy.reshape(strips,-1).argmax(1),energy.shape[1:])''')
(d/'solution/solve.sh').write_text(oracle)
(a/'a-controls/strong_competent_baseline/install').write_text(strong)
