from pathlib import Path
f=Path('solution/back_pro.py')
s=f.read_text()
s=s[:s.index('            prec =')] + '''            # Gaussian core plus sparse uncertain cortical openings.
            noise = sigma**2 * (1.4 if step < 4 else .78)
            prec = torch.full_like(weights, noise/.20**2)
            prec[:28] = noise/.85**2
            center = weights.new_full(weights.shape,.05)
            center[:28] = 0
            if step >= 5:
                prec[28:] = penalty
                center[28:] = mean
            H.diagonal()[:cols] += prec
            rhs[:cols] += prec*(center-weights)
            if step >= 4:
                inv = torch.linalg.inv_ex(H)[0]
                delta = inv@rhs
                # Remove the site's own prior from the joint marginal.
                diagonal = inv.diagonal()[28:cols].reciprocal()
                info = (diagonal-prec[28:]).clamp_min(.1)
                cavity = ((weights[28:]+delta[28:cols])*diagonal-prec[28:]*center[28:])/info
                var = noise/info
                spread = var+.105**2
                odds = -2.46+.5*((var/spread).log()+cavity.square()/var-(cavity-.65).square()/spread)
                prob = (odds*1.12).sigmoid()
                loc = (.65*var+.105**2*cavity)/spread
                post = prob*loc
                unc = (prob*(.105**2*var/spread+(1-prob)*loc.square())).clamp_min(.00003)
                penalty = (noise/unc-info).clamp(min=.005,max=3500)
                mean = ((noise/unc*post-info*cavity)/penalty).clamp(-8,8)
                if step == 16:
                    delta[28:cols] = post-weights[28:]
            else:
                delta = torch.linalg.solve_ex(H, rhs)[0]
''' + s[s.index('            weights.add_'):]
s=s.replace('penalty = (noise/unc-info).clamp(min=.005,max=3500)','penalty = (noise/unc-info).clamp(min=1.,max=3500)').replace('mean = ((noise/unc*post-info*cavity)/penalty).clamp(-8,8)','mean = (post + info*(post-cavity)/penalty).clamp(-2,2)')
s=s.replace('if step in (0,2,5):','if step in (0,2,5,9):').replace('cost = (errors.abs().clamp(max=3)*self.mask).sum((1,2))','''# Profile stripe offsets independently for each ghost hypothesis.
            z = errors.clamp(-2,2)*self.mask
            errors -= z.sum(1,keepdim=True)/(self.mask.sum(0)+4)
            z = errors.clamp(-2,2)*self.mask
            errors -= z.sum(2,keepdim=True)/(self.mask.sum(1)[:,None]+4)
            cost = ((1+(errors/(self.sigma*2.5)).square()).log()*self.mask).sum((1,2))''')
s=s.replace('if step<5:', 'if step<6:').replace('2.8*self.sigma','3.25*self.sigma')
f.write_text(s)
