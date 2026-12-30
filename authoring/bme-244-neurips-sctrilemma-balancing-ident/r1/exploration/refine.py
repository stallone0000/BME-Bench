from pathlib import Path
here=Path(__file__).resolve().parents[1]
root=here.parents[1]/'tasks'/here.name
out=root/'solution/solve.sh'
for f in [out,here/'a-controls/strong_competent_baseline.py']:
 s=f.read_text()
 s=s[:s.index('        avg, sq =')]+'''        # Profile the decoder on the zero-token-mean subspace. Retain
        # the best feasible iterate separately for each cell.
        avg, sq = 0., 0.
        best_loss = torch.full((n,),torch.inf)
        best_h = torch.zeros_like(h)
        with torch.enable_grad():
            for i,rate in enumerate([.038,.034,.029,.023,.017,.011,0.]):
                h.requires_grad_()
                q = readout(self, z0+h)[1]
                loss = (q.sqrt()-target.sqrt()).square().sum(1)
                loss += .14*(torch.log1p(1e4*q)-torch.log1p(1e4*target)).square().mean(1)
                take = loss.detach() < best_loss
                best_h[take] = h.detach()[take]
                best_loss[take] = loss.detach()[take]
                if not rate:
                    break
                g = torch.autograd.grad(loss.sum(),h)[0]
                g -= g.mean(1,keepdim=True)
                avg = .75*avg+.25*g
                sq = .90*sq+.10*g.square()
                step = rate*np.sqrt(1-.90**(i+1))/(1-.75**(i+1))
                h = h.detach() - step*avg/(sq.sqrt()+1e-8)
                h -= h.mean(1,keepdim=True)
                h /= (h.square().mean((1,2),keepdim=True).sqrt()/.249).clamp_min(1)
        return p,best_h.numpy()
'''
 if f==out:
  s=s.replace('            hypotheses.append(pred)\n            costs.append(err)\n','            costs.append(err)\n').replace('        hypotheses = []\n','')
  s=s.replace('        p = np.stack(hypotheses,1)[rows,np.argmin(costs,axis=0)]\n','').replace('        proposals[rows,weights.argmax(1)] = p\n','')
  s+='PY\n'
 f.write_text(s)
