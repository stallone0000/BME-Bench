#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def reconstruct/,$d' encoder.py
cat >> encoder.py <<'PY'
    def reconstruct(self, batch):
        from assay import profiles, unit, register
        import numpy as np
        from scipy.special import softmax
        from scipy.ndimage import gaussian_filter

        a,r = profiles(self,batch['panel'])
        k = len(a)
        n,h,w,_ = batch['atac'].shape
        s = batch['ambient']

        # Row-normalized count likelihood, with partially pooled feature yields.
        def evidence(obs, ref, blank):
            rate = (1-s)*ref+s*blank
            count = obs.sum(-1,keepdims=True)
            total = count.sum((1,2))
            gain = (obs.sum((1,2))+3)/(total*rate.mean(0)+3)
            raw = obs@np.log(rate.T)
            for step in range(3):
                norm = gain@rate.T
                ll = raw-count*np.log(norm)[:,None,None]
                posterior = softmax(ll,axis=-1)
                effective = (posterior*count).sum((1,2))/norm
                gain = (obs.sum((1,2))+2.5)/(effective@rate+2.5)
            # Shared thickness varies between cells. Discount local washout.
            dep = np.sqrt(count[...,0]+.35)
            baseline = gaussian_filter(dep,(0,1,1))
            residual = dep-.55*baseline-.45*dep.mean((1,2),keepdims=True)
            std = np.sqrt((residual**2).mean((1,2),keepdims=True)+.02)
            return ll, np.clip(residual/std,-2.,2.)

        # Cavity messages for contiguous fields, with a mobile cell component.
        def fields(ll,iterations=5,edge=False):
            local = softmax(ll,axis=-1)
            escape = .07
            node = (1-escape)*local+escape/k
            msg = np.ones((4,)+node.shape)
            strength = 6.35
            for _ in range(iterations):
                joint = node*msg.prod(0)
                cavity = joint/msg
                sent = 1+strength*unit(cavity)
                for d in (0,2):
                    axis=1+d//2
                    msg[d]=np.roll(sent[d+1],1,axis=axis)
                    msg[d+1]=np.roll(sent[d],-1,axis=axis)
                msg[0,:,0]=msg[1,:,-1]=msg[2,:,:,0]=msg[3,:,:,-1]=1
            context = unit(msg.prod(0))
            prob = unit(local*((1-escape)*context+escape/k))
            if not edge:
                return prob
            edges = np.zeros(prob.shape[:-1]+(2,))
            for d in range(2):
                c1=unit(msg.prod(0)/msg[2*d+1])
                c2=unit(msg.prod(0)/msg[2*d])
                def shift(x):
                    return np.roll(x,-1,axis=d+1)
                aa=c1*node
                bb=shift(c2*node)
                den=aa.sum(-1)*bb.sum(-1)+strength*(aa*bb).sum(-1)
                same=(local*shift(local)*((escape/k+(1-escape)*c1)*
                    shift(escape/k+(1-escape)*c2)+strength*(
                    (escape/k)**2 * (c1*shift(c2)).sum(-1,keepdims=True)+
                    ((1-escape)**2+2*(1-escape)*escape/k)*c1*shift(c2)))).sum(-1)
                edges[...,d]=np.clip(1-same/den,0,1)
            edges[:,-1,:,0]=edges[:,:,-1,1]=0
            return prob,edges

        A,X=evidence(batch['atac'],a,batch['blank_a'])
        scans=[(A,X)]
        for j,cols in enumerate(batch['measured']):
            scans.append(evidence(batch['rna'][:,j],unit(r[:,cols]),batch['blank_r'][j]))
        # Lookup table of relative motions, including common tissue outside the anchor.
        m=h+4
        grid=np.zeros((m,m),int)
        grid[2:-2,2:-2]=np.arange(h*w).reshape(h,w)+1
        tables=[]
        for turn in range(8):
            oriented=register(grid,turn*9+4)
            for y in range(5):
                for x in range(5):
                    tables.append(oriented[4-y:4-y+h,4-x:4-x+w].ravel())
        lut=np.stack(tables)
        anchor=np.arange(200).reshape(8,5,5)[:,1:-1,1:-1].ravel()
        rich=np.zeros((m,m),int)
        rich[2:-2,2:-2]=np.arange(h*w).reshape(h,w)+1
        ids=np.array([register(rich,i).ravel() for i in range(72)])
        inv=np.argsort(ids,axis=-1)[:,-h*w:]
        pairs=ids[:,inv].transpose(1,0,2)
        lookup={v.tobytes():i for i,v in enumerate(lut)}
        relation=np.array([lookup[row.tobytes()] for row in pairs.reshape(-1,h*w)]).reshape(72,72)
        def flat(x):
            return x.reshape(n,h*w,-1)
        features=[(flat(softmax(ll,-1)),flat(fields(ll,3)),flat(dep)) for ll,dep in scans]
        def match(i,j):
            a,p,x=features[i]
            b,q,y=[v.transpose(0,2,1) for v in features[j]]
            sim=.82*np.log(.02+.98*k*(a@b))+.25*np.log(.04+.96*k*(p@q))
            rho=.46 if i==0 else .54
            sim+=rho*x*y-.215*rho*(x*x+y*y)+.21*rho
            return np.pad(sim,((0,0),(0,0),(1,0)))[:,np.arange(h*w),lut].sum(-1)
        unary=np.stack([match(0,j)[:,anchor] for j in range(1,4)])
        pair={(i,j):match(i+1,j+1)[:,relation] for i in range(3) for j in range(i+1,3)}
        # Joint posterior over registrations. Keep the top marginal modes for fusion.
        marginal=np.empty_like(unary)

        for idx in range(n):
            ab=pair[0,1][idx]+unary[0,idx,:,None]+unary[1,idx]
            ac=pair[0,2][idx]+unary[2,idx]
            cube=ab.astype(np.float32)[:,:,None]+ac.astype(np.float32)[:,None,:]+pair[1,2][idx].astype(np.float32)
            cube-=cube.max()
            cube*=.73
            np.exp(cube,out=cube)
            for j in range(3):
                marginal[j,idx]=cube.sum(tuple(s for s in range(3) if s!=j))
        joint=np.pad(A,((0,0),(2,2),(2,2),(0,0)))
        for j in range(3):
            prob=unit(marginal[j])
            top=np.argsort(-prob,axis=-1)[:,:8]
            table=np.pad(flat(scans[j+1][0]),((0,0),(1,0),(0,0)))
            for pose in top.T:
                moved=table[np.arange(n)[:,None],ids[pose]].reshape(joint.shape)
                weight=prob[np.arange(n),pose,None,None,None]
                joint+=weight*moved
        p,e=fields(joint,5,True)
        p=p[:,2:-2,2:-2].copy()
        e=e[:,2:-2,2:-2].copy()
        e[:,-1,:,0]=e[:,:,-1,1]=0
        return p,e,marginal.argmax(-1).T
PY
