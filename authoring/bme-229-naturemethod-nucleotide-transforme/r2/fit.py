from adapt_paths import *
s=get('solution/solve.sh')
s=s.replace('        z = dense', '''        rollout = att[1] @ ((tracks[0].mean(1)+f)[:,None]*.5)
        frozen = torch.zeros(n,dtype=torch.bool)
        stored = torch.zeros(3,n,dtype=torch.double)
        memo = torch.zeros(4,n,4,dtype=torch.double)
        z = dense''')
s=s.replace('            eligible[h.retired]', '''            frozen[h.ids] = h.pinned | h.busy[bank[h.ids]]
            stored[:,h.ids] = h.bias[1]
            memo[:,h.ids] = h.trace
            eligible[h.retired]''')
s=s.replace('                for j in range(min(4,9-len(h.retired))):','''                allowance = min(4,9-len(h.retired))
                preferred = (0,1,2,4)[p.epoch]
                for j in range(allowance):''').replace('if j==3 and deficit(hit[ids].sum(0))==0 and trial%2==0:', 'if j>=preferred+trial%2 and deficit(hit[ids].sum(0))==0:')
s=s.replace('                    legal[add] = False','                    legal[bank==bank[add]] = False')
s=s.replace('            feature = f[ids]', '''            feature = f[ids]
            old_trace = memo[:,ids]
            fixed = torch.zeros_like(initial, dtype=torch.bool)
            fixed[1] = frozen[ids]
            initial -= initial.mean(-1,keepdim=True)
            initial[1] = torch.where(fixed[1],stored[:,ids],initial[1])''')
s=s.replace('                res = torch.stack([prob @ feature,p2 @ feature])-tracks', '''                direct = prob @ feature
                trace = torch.where(carry,old_trace,direct.mean(1)[:,ids])
                joint = p2 @ ((feature + trace)[:,None]*.5)
                res = torch.stack([direct - tracks[0],joint - rollout])''')
s=s.replace('res.square().mean() / .054**2','(res.square().sum(0)+(p2 @ feature - tracks[1]).square()).mean() / (3*.044**2)')
s=s.replace('                    return val.item(),torch.autograd.grad(val,x)[0]', '''                    grad = torch.autograd.grad(val,x)[0]
                    return val.item(),grad.masked_fill_(fixed.flatten(),0.)''')
s=s.replace('J[:,b.abs().flatten() >= 4.99]', 'J[:,((b.abs() >= 4.99) | fixed).flatten()]').replace('refine(initial-initial.mean(-1,keepdim=True))','refine(initial)')
s=s.replace('        best = float("inf")','        best = float("inf")\n        answer = None').replace('        return answer','''        if answer is None:
            raise ValueError("No admissible support")
        return answer''')
put('solution/solve.sh',s)
