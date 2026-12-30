from pathlib import Path
s=Path('original').read_text()
s=s.replace('        def decode', '''        # Estimate a shared within-system source fraction from whitened means.
        white = torch.linalg.solve_triangular(torch.linalg.cholesky(A@K@A.T), mu, upper=False)
        norm = torch.nn.functional.normalize(white,dim=0)
        group = torch.arange(n)//4
        same = (group[:,None]==group).double()
        rho = ((norm.T@norm)[same.bool() & ~torch.eye(n,dtype=torch.bool)]).mean().clamp(.2,.8)
        spatial = torch.linalg.inv(rho*same+(1-rho)*torch.eye(n,dtype=K.dtype))

        def decode''')
s=s.replace("z = allvars[k:].reshape(p,l,n)","""step = allvars[k:].reshape(n,p*l,1)
            z = initial + (transform@step).squeeze(-1).T.reshape(p,l,n)*scale""").replace("discrepancy(clean,allvars[:k]) + ((prec @ x)*x)","discrepancy(clean,origin+factor*allvars[:k]) + ((prec @ x @ spatial)*x)")
s=s[:s.index('        for ridge')]+'''        # Project conditional uncertainty onto the tangent planes of
        # the packet variance constraints before refining on the spheres.
        prec = torch.linalg.inv(K)
        origin = torch.from_numpy(fit.x[:k])
        for iterations in (55,70):
            initial = torch.nn.functional.normalize(initial-initial.mean(1,keepdim=True),dim=1)
            radial = initial.permute(2,0,1)[:,:,None,:]*torch.eye(p,dtype=K.dtype)[None,:,:,None]
            cross = radial.flatten(2) @ conditional
            gram = cross @ radial.flatten(2).mT
            cov = conditional - cross.mT @ torch.linalg.solve(gram+1.e-6*torch.eye(p),cross)
            transform = torch.linalg.cholesky(cov+1.e-5*torch.eye(p*l))
            initial = initial*(l**.5*sd[:,None])
            factor = .014/(origin.sigmoid()+.04)
            fit = minimize(f, np.zeros(k+p*l*n), jac=True, method='L-BFGS-B',
                           options=dict(maxiter=iterations,maxcor=30))
            step = torch.from_numpy(fit.x[k:]).reshape(n,p*l,1)
            initial = initial + (transform@step).squeeze(-1).T.reshape(p,l,n)*scale
            origin = origin + factor*torch.from_numpy(fit.x[:k])
        return decode(initial)[0], origin.sigmoid()
'''
import sys
Path(sys.argv[1]).write_text(s)
