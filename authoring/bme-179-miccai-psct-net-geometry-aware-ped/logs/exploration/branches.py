from pathlib import Path
a=Path(__file__).parent
s=(a/'tractcases.py').read_text().replace('40,52,180','40,52,210').replace('poles=centers(10)','poles=centers(5)').replace('math.pi,(10,1)','math.pi,(5,1)').replace('np.arange(18)-8.5','np.arange(14)-6.5')
s=s.replace('knots=F.normalize(paths().reshape(-1,3))','''branches=paths()[:,None,:,:]+normal[:,None,None,:]*cuda([-1.,0,1])[None,:,None,None]*.053
    knots=F.normalize(branches.reshape(-1,3))''')
s=s.replace('rng.choice(10,int(round(count/3)),replace=False)','rng.choice(5,min(5,int(round(count/3.5))),replace=False)').replace('rng.integers(7,15)','rng.integers(6,13)').replace('tract*18+rng.integers(19-length)','tract*42+14*rng.integers(3)+rng.integers(15-length)').replace('rng.uniform(.34,.58)','rng.uniform(.4,.66)')
Path('tests/cases.py').write_text(s)
s=(a/'tractsolver.py').read_text().replace('torch.arange(18','torch.arange(14').replace('range(7,15)','range(6,13)').replace('range(19-l)','range(15-l)').replace('blocks = torch.arange(10,device=data.device)[:,None]*18+i[None,:]+28','''spans = torch.block_diag(spans,spans,spans)
        blocks = torch.arange(210,device=data.device).view(5,42)+28''').replace('torch.eye(18','torch.eye(42').replace('mu = .46','mu = .53').replace('logp -= 4.22','logp -= 3.6')
Path('solution/back_pro.py').write_text(s)
s=(a/'a-controls/joint.py').read_text().replace('torch.arange(18','torch.arange(14').replace('range(7,15)','range(6,13)').replace('range(19-l)','range(15-l)').replace('blocks = torch.arange(10,device=data.device)[:,None]*18+i[None,:]+28','blocks = torch.arange(210,device=data.device).view(15,14)+28').replace('torch.eye(18','torch.eye(14')
s=s[:s.index('                    # Euclid')]+'''                    # Combine adjacent tracks for interval recovery. Select
                    # lateral location by the fitted density within this arc.
                    combined = z.view(5,3,14).sum(1)
                    dot = combined@spans.T
                    width = spans.sum(1)
                    level = (dot/width).clamp(.4,.66)
                    cost = level*(width*level-2*dot)
                    val,idx = cost.min(1)
                    support = spans[idx]*(val<0)[:,None]
                    scores = (z.view(5,3,14)*support[:,None,:]).sum(2)
                    location = torch.nn.functional.one_hot(scores.argmax(1),3)
                    best = (location[:,:,None]*support[:,None,:]).view(15,14)
''' +s[s.index('                reg = (eye[None]'):]
s=s.replace('.46*best','.53*best').replace('clamp(.34,.58)','clamp(.4,.66)').replace('clamp_(0,.65)','clamp_(0,.66)').replace('noise*.12/','noise*.093/')
(a/'a-controls/joint.py').write_text(s)
