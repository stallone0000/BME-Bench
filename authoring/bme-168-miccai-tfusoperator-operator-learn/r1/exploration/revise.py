from pathlib import Path
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
s=(r/'v1.py').read_text()
s=s[:s.index('        prior=options[')]+'''        ranking=np.argsort((score/sigma**2).sum(1))
        cov=np.zeros((24,24))
        cov[:16,:16]=self.cov
        cov[16:,16:]=sd**2*I
        precision=np.linalg.inv(cov+np.eye(24)*1.e-12)

        def fit(branch):
            prior=options[branch]
            x=prior
            for i in range(8):
                y,J=model(x[None],True)
                _,ind,M=register(y,c['trace'],layout)
                idx=(np.arange(3)[:,None],ind[0])
                R=M[0]/sigma[:,None,None]
                r=(R@(y[0][idx]-c['trace'])[...,None]).reshape(-1)
                D=(R@J[idx]).reshape(-1,24)
                post=np.linalg.inv(precision+D.T@D)
                delta=x-prior
                step=post@(D.T@r+precision@delta)
                x=x-step
                if abs(step).max()<1.e-6:
                    break
            cost=r@r+delta@precision@delta
            if branch:
                cost+=2*np.log(.55*8/.45)
            return cost,x,post

        # If data and selected load are incompatible, re-profile all alternatives.
        best=fit(ranking[0])
        if best[0]>1.8*(3*len(t)-12):
            for branch in ranking[1:]:
                trial=fit(branch)
                if trial[0]<best[0]:
                    best=trial
        _,x,post=best
        self.state=F@x
        self.cov=F@post@F.T
        current=self.base+h@self.state
        return current[:16],current[16:].clip(-1.5,.95)
'''
(t/'solution/inverse.py').write_text(s)
p=r/'controls.py'
s=p.read_text()
i=s.index('        s=p.read_text()')
j=s.index('        p.write_text(s)',i)
s=s[:i]+'''        s=p.read_text().replace('        cov[:16,:16]=self.cov','        # Condition on the last endpoint as fixed in this step.')
'''+s[j:]
p.write_text(s)
