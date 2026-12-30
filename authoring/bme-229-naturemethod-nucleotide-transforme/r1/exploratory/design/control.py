from pathlib import Path
s = Path("v3").read_text()
# A rolling greedy policy with a synchronized shared weight refit.
p = s.index("        def refine")
q = s.index("        def conserve")
fit = '''        def refine(bias):
            b = bias.clone().requires_grad_()
            for penalty, steps in [(1500.,55),(5e4,70),(2.e6,90),(1.e8,100)]:
                opt = torch.optim.LBFGS([b], max_iter=steps, history_size=50,
                                        tolerance_grad=1.e-11, tolerance_change=1.e-13,
                                        line_search_fn='strong_wolfe')
                def closure():
                    opt.zero_grad()
                    loss = energy(b,penalty) + 5*(b.abs()-4.6).relu().square().sum()
                    loss.backward()
                    return loss
                opt.step(closure)
            return b.detach().clamp(-5,5)
'''
Path('strong').write_text(s[:p]+fit+'        return ids, refine(initial-initial.mean(-1,keepdim=True))\n')
Path('static').write_text(s[:s.index('            legal[ids] = False')]+s[s.index('        ids = ids.sort()'):s.index('        carry =')]+'''        return ids, (initial-initial.mean(-1,keepdim=True)).clamp(-5,5)
''')
