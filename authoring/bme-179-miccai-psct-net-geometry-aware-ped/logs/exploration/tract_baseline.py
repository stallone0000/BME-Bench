from pathlib import Path
a=Path(__file__).parent/'a-controls'
s=Path('solution/back_pro.py').read_text()
s=s[:s.index('            # Shared anatomy') if '            # Shared anatomy' in s else s.index('        # Shared anatomy')]+'''        diff = eye.diff(dim=0)
        for step in range(17):
            cols = len(weights)
            H = atlas.new_zeros((cols+2*states[0].size,)*2)
            rhs = H[0].clone()
            for v,state in enumerate(states):
                state.add_system(design[:,v], weights, H, rhs, cols+v*state.size, step)
            noise = sigma**2
            # Smooth ridge followed by reweighted TV on individual seams.
            H.diagonal()[:28] += noise/.85**2
            rhs[:28] -= noise/.85**2*weights[:28]
            z = weights[blocks]
            if step < 10:
                tv = noise*2.6/torch.sqrt(z.diff(dim=1).square()+.075**2)
                reg = (diff.T*tv[:,None,:])@diff + eye[None]*noise/.215**2
                H[row,col] += reg
                rhs[blocks] += noise*.12/.215**2-(reg@z.unsqueeze(-1)).squeeze(-1)
            else:
                if step==10:
                    # Euclidean projection onto the feasible path set.
                    dot = z@spans.T
                    width = spans.sum(1)
                    level = (dot/width).clamp(.34,.58)
                    cost = level*(width*level-2*dot)
                    val,idx = cost.min(1)
                    best = spans[idx]*(val<0)[:,None]
                reg = (eye[None]-best[:,:,None]*best[:,None,:]/best.sum(1).clamp_min(1)[:,None,None])*(noise/.012**2)
                reg += eye[None]*(noise/.255**2)
                H[row,col] += reg
                rhs[blocks] += (reg@(.46*best-z).unsqueeze(-1)).squeeze(-1)
            delta = torch.linalg.solve_ex(H,rhs)[0]
            weights.add_(delta[:cols])
            weights[:28].clamp_(-2.,2.)
            weights[28:].clamp_(0,.65)
            for state,update in zip(states,delta[cols:].chunk(2)):
                state.update(update)
        weights[blocks] = best*((weights[blocks]*best).sum(1)/best.sum(1).clamp_min(1)).clamp(.34,.58)[:,None]
''' +s[s.index('        return (atlas+'):]
(a/'joint.py').write_text(s)
