from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
s=(here/'fit').read_text()+(here/'opt').read_text()
s=s.replace('reg = .025 + .45*(freq/12)**4','reg = .025 + 2.4*(freq/12)**4.3')
s=s.replace('x,y,z = (torch.pi*(p/extent)[:,:,None]*k).sin().unbind(1)','''phase = torch.pi*k/extent[:,None]
        left = p.floor()
        x,y,z = torch.lerp((left[:,:,None]*phase).sin(), ((left+1)[:,:,None]*phase).sin(),
                           (p-left)[:,:,None]).unbind(1)''')
s=s.replace('        for it in range(11):','''        # First stabilize axial motion, which is independent of lateral distortion.
        for it in range(5):
            trans = basis.T*weight
            normal = trans@basis
            normal.diagonal().add_(reg)
            zfit = basis@solve(normal,trans@target[:,2:])
            err = (zfit-target[:,2:]).flatten()
            weight = (1+(err/max(.19,1.*.5**it)).square()).reciprocal()
        q[:,2:] = p[:,2:]+zfit
        ridge_scale = 1.
        # Jointly update the unknown moving positions, slice geometry and
        # probability of a gross mismatch, with separate gain and drift priors.
        for it in range(14):''')
s=s.replace('+= reg','+= reg*ridge_scale')
s=s[:s.index('            width =')] + '''            scan = xy[len(reg):].view(2,3,d,2)
            curvature = scan.diff(n=2,dim=2).norm(dim=-1)
            stiffness = p.new_tensor([1.55,12.,12.])[None,:,None]
            smooth = stiffness/(1+(curvature/.21)**3)
            error = residual.view(2,-1,3).norm(dim=-1)
            sigma = (error.median(1,keepdim=True).values/1.94).clamp(.04,.18)
            radius = (sigma*3).clamp_min(max(.16,1.3*.62**it))
            weight = (1+(error/radius)**4).reciprocal().flatten()
            ridge_scale = (sigma.mean()/.075).square().clamp(.55,3.)
''' +s[s.index('        self.scan ='):]
s=s[:s.index('        err = (r-q')] + '''        # Robust scale and local confusion rate from the observed residuals.
        delta = r-q-F.pad(offset,(0,1))
        err = (delta*delta.new_tensor([1.,1.,1.18])).norm(dim=-1)
        scale = (err.median(1,keepdim=True).values/1.96).clamp(.045,.18)
        layers = torch.arange(d,device=p.device)
        kernel = (1-(depth[:,:,None]-layers).abs()/3.7).clamp_min(0)
        def local(values):
            v = (values[:,:,None]*kernel).sum(1)/kernel.sum(1).clamp_min(1)
            return (v[:,None]*kernel).sum(2)/kernel.sum(2)
        tail = local(((err>2.65*scale)&(err<.65)).float())
        odds = ((tail+.06)/.22).log()
        width = scale*(.83+.34*depth/(d-1))
        return torch.sigmoid(5.35-1.86*err/width-1.7*odds)

''' +s[s.index('    def bead_field'):]
s=s.replace('strength = .042 if scale == 2 else .052','strength = .17 if scale == 2 else .20').replace('d[...,2] *= .60','d[...,2] *= .47').replace('2:.21,1:.15','2:.15,1:.107')
(t/'solution/extension').write_text(s)
