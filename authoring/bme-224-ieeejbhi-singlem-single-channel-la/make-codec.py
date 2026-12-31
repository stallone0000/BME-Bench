from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
base=(a/'r1/basegain').read_text()
s=base[:base.index('        for row in fit:')]+'''        def remove(row, gram, energy):
            row = row.copy()
            for _ in range(8):
                response = np.convolve(row, gram, 'same')
                c = np.r_[0., response.cumsum()]
                score = c[ends] - c[starts]
                gain = np.rint(score/(16*energy[:,None])).clip(-3,3)*16
                improvement = gain*(2*score - gain*energy[:,None])
                improvement[ends > 436] = -np.inf
                d, i = np.unravel_index(improvement.argmax(), improvement.shape)
                if improvement[d,i] < .8:
                    break
                row[starts[i]:ends[d,i]] -= gain[d,i]
            return row

        # A page densely covered by offsets may mimic an incorrect
        # lane calibration. Refit both nuisance states on suspect rows.
        def cost(row):
            return np.linalg.norm(np.convolve(row, h, 'same')[20:-20])
        raw = x.cpu().numpy()
        alt = firwin(45, 57, pass_zero=False, fs=128)
        g2 = np.convolve(alt, alt[::-1])
        e2 = np.array([np.linalg.norm(np.convolve(alt, np.ones(j)))**2
                       for j in range(1, 25)])
        wide = firwin(35, 53, pass_zero=False, fs=128)
        g3 = np.convolve(wide, wide[::-1])
        e3 = np.array([np.linalg.norm(np.convolve(wide, np.ones(j)))**2
                       for j in range(1, 25)])
        for i, obs in enumerate(fit):
            best = remove(obs, gram, energy)
            if cost(best) > .65:
                best = min(best, remove(obs, g2, e2), remove(obs, g3, e3), key=cost)
                for j in range(4):
                    if cost(best) <= .65:
                        break
                    page = slice(116*j,116*(j+1))
                    trial = obs.copy()
                    for g in grid:
                        trial[page] = raw[i,page]/(1+g*phase)
                        best = min(best, remove(trial, gram, energy), key=cost)
            fit[i] = best
'''+base[base.index('        x = torch.as_tensor'):]
s=s.replace('            point = coeff.detach().requires_grad_()', '            point = torch.cat((coeff, -coeff)).requires_grad_()')
s=s.replace('            return torch.stack(rows,1)* (1000/math.sqrt(128))','''            Jp, Jm = torch.stack(rows,1).chunk(2)
            return torch.cat([Jp, -Jm],1)*(1000/math.sqrt(256))''')
s=s.replace('torch.eye(128,','torch.eye(256,').replace('penalty = .115','penalty = .085')
s=s.replace('        del J\n','').replace('        goal = self.model.receive(x)','''        # Initialize the inverse Hessian from the restricted local model.
        sub = J.gather(2,where[:,None,:].expand(-1,J.shape[1],-1))
        del J
        diag = 2 + 8*(where < 95).float()
        reg_diag = (penalty / scale.square()) * diag
        A = sub.mT @ sub + torch.diag_embed(reg_diag)
        initial = .4 * torch.cholesky_inverse(torch.linalg.cholesky(A))
        del sub, A
        def clients(r):
            return self.model.receive(torch.cat([r, -r])).reshape(2,len(r),2,4,16)
        goal = clients(x)''').replace('self.model.receive(y)', 'clients(y)').replace('            loss = err.square().mean((1,2,3))','''            mse = err.square().mean((3,4))
            loss = mse.square().mean(0).clamp_min(1e-30).sqrt().mean(1)''')
s=s.replace('        eye = torch.eye(K, device=x.device)\n','').replace('H = eye[None]*scale[:,:,None].square()*.0004','H = initial').replace('range(205)','range(96)')
(t/'solution/codec').write_text(s)
