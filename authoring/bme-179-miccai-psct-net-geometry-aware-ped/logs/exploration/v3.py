from pathlib import Path
f=Path('solution/back_pro.py')
s=Path(__file__).with_name('v2.py').read_text()
s=s.replace('        d = cam.d\n','')
s=s.replace('class Frame:', '''def move(x, r, c):
    d = x.size(-1)
    return torch.nn.functional.pad(x,(c,-c,r,-r))


class Frame:''')
s=s.replace('x.roll(r,-2)','move(x,r,0)').replace('z.roll(c,-1)','move(z,0,c)').replace('x.roll(self.shift,(-2,-1))','move(x,*self.shift)')
s=s.replace('q.roll(c,1)','move(q,0,c)').replace('q.roll(r,0)','move(q,r,0)').replace('other.roll(c,1)','move(other,0,c)').replace('other.roll(r,0)','move(other,r,0)')
s=s.replace('        primary = self.primary(q)\n        if step in (0,2,5,9):\n            trials = torch.stack([q.roll(s,(0,1)) for s in self.candidates])', '''        if step in (0,3,8):
            padded = torch.nn.functional.pad(q,(5,5,5,5))
            bank = padded.unfold(0,d,1).unfold(1,d,1).reshape(121,d,d)
            ids = [(5-r)*11+5-c for r,c in self.candidates]
            trials = bank[ids]
            if step == 0:
                # Joint initial search over both exposures with gains profiled out.
                offsets = [(i*.49,j*.49) for i in (-1,0,1) for j in (-1,0,1)]
                prim = []
                for a,b in offsets:
                    t = q.lerp(move(q,1 if a>0 else -1,0),abs(a))
                    prim.append(t.lerp(move(t,0,1 if b>0 else -1),abs(b)))
                stack = torch.stack(prim)
                # Remove broad stripe components from the detector for matching.
                base = .69*q+.31*trials.mean(0)
                e0 = (obs-base).clamp(-2,2)*self.mask
                target = obs-.8*e0.sum(0)/(self.mask.sum(0)+2)-.8*e0.sum(1)[:,None]/(self.mask.sum(1)[:,None]+2)
                bank = torch.cat((stack,trials)).flatten(1)
                y = target.clamp(-.5,19).flatten()
                masks = self.mask.flatten()
                mat = (bank*masks)@bank.T
                beta = bank@(masks*y)
                ab = mat[:9,9:]
                aa,bb = mat.diagonal()[:9,None],mat.diagonal()[None,9:]
                ay,by = beta[:9,None],beta[None,9:]
                det = aa*bb-ab.square()
                a = ((ay*bb-by*ab)/det).clamp(.4,.95)
                b = ((by*aa-ay*ab)/det).clamp(.17,.51)
                cost = a*(aa*a-2*ay)+b*(bb*b-2*by)+2*ab*a*b
                i,j = divmod(int(cost.argmin()),len(trials))
                self.x[3],self.x[4] = offsets[i]
                self.signs = tuple(1 if val>=0 else -1 for val in offsets[i])
                self.x[2] = b[i,j]/(a[i,j]+b[i,j])
        primary = self.primary(q)
        if step in (0,3,8):''')
s=s.replace('    d = x.size(-1)\n','')
f.write_text(s)
