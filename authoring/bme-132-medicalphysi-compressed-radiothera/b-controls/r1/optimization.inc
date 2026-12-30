    def plan(self,S,H,W):
        c=self.case
        F,R,t=c['fractions'],c['rx'],c['step']
        u=R/F
        B=(S.toarray()+H@W)@c['transfer']
        b,h,w=c['shape']
        k=c['region']
        target=k==0
        n=B.shape[1]
        q=cp.Variable(n,nonneg=True)
        rows=cp.reshape(q,(b*h,w),order='C')
        sweep=rows[:,0]+cp.sum(cp.pos(cp.diff(rows,axis=1)),axis=1)
        slots=c['windows'][t].repeat(h)
        constraints=[q<=c['cap']/u,sweep<=slots-1e-6]
        goal=(F-c['delivered'][target])/(F-t)
        dx,dy,ny,nx=neighbors(c['shape'])
        Q=(1.2*(dx.T@dx)/nx+.8*(dy.T@dy)/ny).toarray()
        for j,wt in enumerate([.4,.32,.28],1):
            M=B[k==j]
            Q+=wt*(M.T@M)/len(M)
        A=B[target]
        Q=.014*Q+1.05*A.T@A/len(A)
        g=A.T@(goal+.05)/len(A)
        loss=cp.quad_form(q,cp.psd_wrap(Q))-2*g@q
        prev=np.maximum(c['delivered'],c['predicted'])
        allowed=np.minimum(1.275,(F*c['max_gy'][k]/R-prev)/(F-t)-.004)
        for j,a in enumerate(c['ab']):
            mask=k==j+1
            vol=c['cc'][mask]
            weights=vol/vol.sum()
            constraints.append((weights@B[mask])@q<=(F*c['mean_gy'][j]/R-weights@prev[mask])/(F-t)-.004)
            squares=np.maximum(c['squares'],c['predicted_squares'])
            rem=(F*c['hot'][j]*(a+u)-a*prev[mask]-u*squares[mask])/(F-t)
            allowed[mask]=np.minimum(allowed[mask],(np.sqrt(a*a+4*u*rem)-a)/(2*u)-.004)
        for _ in range(10):
            cp.Problem(cp.Minimize(loss),constraints).solve(solver='CLARABEL')
            x=np.maximum(0,q.value)
            active=B@x>allowed+1e-7
            if not active.any(): break
            constraints.append(B[active]@q<=allowed[active])
        y=x.reshape(-1,w)
        used=np.maximum(0,np.diff(y,axis=1,prepend=0)).sum(1)
        y*=np.minimum(1,slots/np.maximum(used,1e-10))[:,None]
        return np.clip(u*x,0,c['cap'])
