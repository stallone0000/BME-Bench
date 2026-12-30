from pathlib import Path
a=Path(__file__).parent
s=(a/'dots.py').read_text()
s=s[:s.index('    knots=')] + '''    poles=centers(10)
    horizontal=F.normalize(torch.stack((-poles[:,1],poles[:,0],torch.zeros_like(poles[:,0])),1))
    vertical=torch.linalg.cross(poles,horizontal)
    theta=cuda(rng.uniform(0,math.pi,(10,1)))
    tangent=horizontal*theta.cos()+vertical*theta.sin()
    normal=torch.linalg.cross(poles,tangent)
    arc=cuda(np.arange(18)-8.5)[None,:,None]*.102
    def paths():
        return poles[:,None,:]*arc.cos()+tangent[:,None,:]*arc.sin()+normal[:,None,:]*.026*(arc*9).sin()
    knots=F.normalize(paths().reshape(-1,3))
    gap=torch.exp((knots@coords-1)*365)
''' + s[s.index('    basis='):]
s=s[:s.index('    pick=')]+'''    pick=rng.choice(10,int(round(count/3)),replace=False)
    for tract in pick:
        length=int(rng.integers(7,15))
        start=int(tract*18+rng.integers(19-length))
        opening[start:start+length]=float(rng.uniform(.34,.58))
''' +s[s.index('    modes='):]
s=s.replace('roi>.24','roi>.18')
Path('tests/cases.py').write_text(s)
s=(a/'v3solver.py').read_text()
s=s.replace('        # Shared anatomy', '''        # Contiguous support hypotheses, one bank per suture.
        i = torch.arange(18,device=data.device)
        spans = torch.stack([((i>=j)&(i<j+l)).float() for l in range(7,15) for j in range(19-l)])
        blocks = torch.arange(10,device=data.device)[:,None]*18+i[None,:]+28
        row = blocks[:,:,None]
        col = blocks[:,None,:]
        eye = torch.eye(18,device=data.device)
        # Shared anatomy''')
s=s[:s.index('            # Gaussian core')]+'''            noise = sigma**2 * (1.15 if step<5 else .8)
            prec = torch.full_like(weights, noise/.18**2)
            prec[:28] = noise/.85**2
            center = weights.new_full(weights.shape,.135)
            center[:28] = 0
            if step < 5:
                H.diagonal()[:cols] += prec
                rhs[:cols] += prec*(center-weights)
                delta = torch.linalg.solve_ex(H,rhs)[0]
            else:
                if step == 5:
                    reg = eye[None]*prec[blocks][:,:,None]
                    mean = center[blocks]
                H.diagonal()[:28] += prec[:28]
                rhs[:28] -= prec[:28]*weights[:28]
                H[row,col] += reg
                rhs[blocks] += (reg@(mean-weights[blocks]).unsqueeze(2)).squeeze(2)
                inv = torch.linalg.inv_ex(H)[0]
                delta = inv@rhs
                # Profile away both cameras and all other anatomical modes.
                precision = torch.linalg.inv_ex(inv[row,col])[0]
                raw = (weights+delta)[blocks]
                info = precision-reg
                score = (precision@raw.unsqueeze(2)-reg@mean.unsqueeze(2)).squeeze(2)
                norm = ((spans@info)*spans).sum(-1)/noise
                b = score@spans.T/noise
                # Marginalize opening depth, then normalize over the closed
                # state and all possible lengths and positions of the aperture.
                v = .079**2
                mu = .46
                var = (norm+1/v).reciprocal()
                mag = (b+mu/v)*var
                logp = .5*((var/v).log()+mag.square()/var-mu**2/v)
                logp -= 4.22
                post = torch.softmax(torch.cat((logp,logp[:,:1]*0),1),1)[:,:-1]
                mean = (post*mag)@spans
                cov = (spans.T*(post*(mag.square()+var))[:,None,:])@spans - mean[:,:,None]*mean[:,None,:]
                reg = noise*torch.linalg.inv_ex(cov+.0006*eye)[0]
                if step==16:
                    delta[blocks] = mean-weights[blocks]
''' +s[s.index('            weights.add_'):]
Path('solution/back_pro.py').write_text(s)
