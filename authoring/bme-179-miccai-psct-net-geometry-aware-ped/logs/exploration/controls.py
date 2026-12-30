from pathlib import Path
a=Path(__file__).parent/'a-controls'
s=Path('solution/back_pro.py').read_text()
simple=s[:s.index('            # Gaussian core')] + '''            # Bounded joint MAP, robust noise and adaptive sparsity.
            noise = sigma*sigma
            reg = torch.full_like(weights, noise/.85**2)
            if step < 5:
                reg[28:] = noise/.19**2
                rhs[28:cols] += reg[28:]*.05
            elif step < 11:
                reg[28:] = noise*1.35/(weights[28:].square()+.052**2)
            else:
                selected = weights[28:]>.29
                reg[28:] = torch.where(selected,noise/.12**2,noise/.014**2)
                rhs[28:cols] += reg[28:]*.65*selected
            H.diagonal()[:cols] += reg
            rhs[:cols] -= reg*weights
            delta = torch.linalg.solve_ex(H,rhs)[0]
''' +s[s.index('            weights.add_'):]
(a/'joint.py').write_text(simple)
static=s[:s.index('        # Start with')] + '''        # Registered nominal detector, robust ridge reconstruction.
        q = data/(1-.016*data).clamp_min(.4)
        B = design.flatten(1)
        w = modes.new_zeros(len(modes))
        regularizer = w.new_full(w.shape,(sigma/.18)**2)
        regularizer[:28] = (sigma/.85)**2
        for _ in range(8):
            e = (q-base).flatten()-w@B
            W = valid.flatten()*(1+(e/(4*sigma)).square()).reciprocal()
            lhs = (B*W)@B.T+torch.diag(regularizer)
            w = torch.linalg.solve(lhs,(B*W)@(q-base).flatten())
            w[:28].clamp_(-2,2)
            w[28:].clamp_(0,.85)
        return (atlas+(w@modes.flatten(1)).view_as(atlas)).clamp_(0,1)
'''
(a/'static.py').write_text(static)
