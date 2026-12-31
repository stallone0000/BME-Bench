from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[1]/'tasks'/here.name
c=here/'a-controls'
oracle=(t/'solution/codec').read_text()
front=oracle[:oracle.index('        x = torch.as_tensor')]
(c/'front').write_text(front)
# Optimize both signs and grids at high precision on fixed support.
baseline=oracle[:oracle.index('        # Compute one independent')]+'''
        tail = coeff.scatter(1,where,0.).norm(dim=1).clamp_min(.01)
        penalty = .085
        # Preserve DC through 13 Hz, spend remaining slots on largest coefficients.
        energy = coeff.abs()
        energy[:,:95] = torch.inf
        where = energy.topk(K).indices
        base = coeff.gather(1,where)
        synthesis = mat.T[where]
        scale = tail[:,None]
'''+oracle[oracle.index('        # Initialize the inverse'):].replace('''        sub = J.gather(2,where[:,None,:].expand(-1,J.shape[1],-1))
        del J''','''        point = torch.cat([x,-x]).requires_grad_()
        features = self.model.receive(point).flatten(1)
        rows = []
        for j in range(features.shape[1]):
            rows.append(torch.autograd.grad(features[:,j].sum(),point,retain_graph=True)[0])
        Jp,Jm = torch.stack(rows,1).chunk(2)
        del features, point, rows
        sub = (torch.cat((Jp,-Jm),1) @ synthesis.mT)*(1000/math.sqrt(256))''').replace('range(96):','range(110):')
(c/'strong').write_text(baseline)
# Both grids, single polarity, full Round 1 sparse optimizer.
old=(t.parents[1]/'easy-pool'/(here.name+'__round-1')/'solution/codec').read_text()
(c/'decoupled').write_text(front+old[old.index('        x = torch.as_tensor'):])
