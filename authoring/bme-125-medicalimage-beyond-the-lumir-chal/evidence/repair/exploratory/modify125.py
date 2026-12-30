from pathlib import Path
import sys
p=Path(sys.argv[1])
s=Path('evidence/repair/initial/optimize.py').read_text().replace('features(img):','features(img, fine=False):').replace('gaussian(a, 2.5)','gaussian(a, 1.15 if fine else 2.5)').replace('mass+.006','mass+(.001 if fine else .006)')
s=s.replace('    for blur','    fine = False\n    for blur').replace('        images =', '''        spin = 0.
        if blur < .3:
            texture = np.stack([features(t[0,0].numpy(), True) for t in (fixed,moving)])
            a,b = warp(torch.from_numpy(texture),torch.stack([-v,v])*.5)
            valid = (a[1]*b[1] > .95)
            corr = torch.cosine_similarity(a[0][valid], b[0][valid],dim=0)
            print("corr",float(corr),flush=True)
            fine = corr > .65
            if fine:
                desc = texture
                w, stiffness, tau = (1.,.1,.05), 24., .1
                spin = rotation(v, spacing, desc[:,1].sum(0)>0)
        images =''').replace('            robust = torch.rsqrt(1+err**2/.25)', '''            if fine:
                support = (left[1]*right[1]/weight[1].square()).clamp(0,1)
                g = lambda t: torch.from_numpy(gaussian(t.numpy(),2.0))
                err[0] -= g(support*err[0])/g(support).clamp_min(.05)
                avg = .5*(left[0]+right[0])
                scale = torch.sqrt(.08/(.01+g(err[0]**2))) * torch.rsqrt(1.+avg.square()*5)
                grad[:,0] *= scale
                err[0] *= scale
            robust = torch.rsqrt(1+err**2/(.03 if fine else .25))''').replace('solve(tau*v + force)', 'spin + solve(tau*(v-spin) + force)')
s=s.replace('def align', '''def rotation(v, spacing, support):
    """Fit the skew part of the physical velocity gradient over brain tissue."""
    axes = [(np.arange(n)-(n-1)/2)*h for n,h in zip(v.shape[1:],spacing)]
    xyz = np.stack(np.meshgrid(*axes,indexing='ij'),-1)
    a = xyz[support]
    b = v.numpy().transpose(1,2,3,0)[support]*spacing
    mat = np.linalg.lstsq(a-a.mean(0),b-b.mean(0),rcond=None)[0]
    spin = (mat-mat.T)*.5
    return torch.from_numpy(((xyz@spin)/spacing).transpose(3,0,1,2).astype('f'))


def align''')
p.write_text(s)
