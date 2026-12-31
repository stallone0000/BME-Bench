from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
s=(here/'gel1.ext').read_text()
s=s[:s.index('            self.bulk =')] + '''            win = (1-self.base.square()).prod(-1,keepdim=True).square()
            modes = torch.cat((win,win*self.base),-1).view(-1,4)
            self.modes = modes/modes.norm(dim=0)
            self.rel = torch.zeros_like(field)
''' +s[s.index('            self.m ='):]
s=s[:s.index('        residual = trial-self.anchor')] + '''        # Infer bulk slippage in material coordinates. Preserve the fine
        # deformation while changing its parameterization.
        def project(x):
            return (self.modes@(self.modes.T@x.reshape(-1,3))).view_as(x)
        for _ in range(2):
            anchor = self.rel+self.sample(self.anchor,self.rel)
            self.rel = self.rel+project(trial-anchor)
        anchor = self.rel+self.sample(self.anchor,self.rel)
        strength = {4:.58,2:.28,1:.20}[scale]
        trial = torch.lerp(trial,anchor,strength)*self.inside
''' +s[s.index('        delta = trial-field'):]
s=s.replace('prod(-1,keepdim=True).square()','prod(-1,keepdim=True).clamp_min(0).pow(1.2)')
(t/'solution/extension').write_text(s)
