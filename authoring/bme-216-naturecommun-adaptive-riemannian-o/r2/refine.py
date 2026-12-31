from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
s=(here/'initial.ext').read_text().replace('F.grid_sample(field.movedim','F.grid_sample(self.bead_field(field).movedim')
s=s.replace('        if index == 0:', '''        if self.anchor is None:
            return field.clone()
        if index == 0:''')
s=s.replace('            self.m = torch.zeros_like(field)', '''            # Release coherent relative motion over a large footprint while
            # retaining the finer structure supported by tracer displacements.
            self.bulk = []
            for n in field.shape[:3]:
                k = torch.arange(1, min(n-1,5), device=field.device)
                a = torch.sin(torch.linspace(0,torch.pi,n,device=field.device)[:,None]*k)
                a[-1] = 0
                taper = (1+((k-1)/1.6)**6).reciprocal()
                self.bulk.append((a*taper)@a.T*(2/(n-1)))
            self.m = torch.zeros_like(field)''')
s=s.replace('        g = self.filter_field(gradient)', '''        if scale==4 and index < 5:
            delta = self.anchor-field
            return field + delta*(.62/delta.norm(dim=-1).amax().clamp_min(.62))
        g = self.filter_field(gradient)''')
s=s.replace('d[...,2] *= .47','d[...,2] *= .63').replace('2:.15,1:.107','2:.15,1:.105')
s=s[:s.index('        if getattr(self, "anchor"')] + '''        residual = trial-self.anchor
        self.kernels,self.bulk = self.bulk,self.kernels
        low = self.filter_field(residual)
        self.kernels,self.bulk = self.bulk,self.kernels
        strength = {4:.42,2:.30,1:.22}[scale]
        trial = trial-strength*(residual-low)
''' + s[s.index('        delta = trial-field'):]
(t/'solution/extension').write_text(s)
