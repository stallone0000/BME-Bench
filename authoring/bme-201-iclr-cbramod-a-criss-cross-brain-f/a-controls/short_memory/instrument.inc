    def transfer(self, pilot, mask, cotangent, basis):
        rows = []
        for part in cotangent.split(12):
            x = pilot.expand(len(part),-1,-1,-1).clone().requires_grad_()
            out = self.patch_embedding(x/100,mask.expand(len(part),-1,-1))
            rows.append(torch.autograd.grad(out,x,part)[0])
        self.gradient = torch.cat(rows).double()
        self.fields = basis
        return self.gradient.flatten(1) @ basis.flatten(1).double().T

    def recover(self, response, data, sigma, active, faults, groups):
        from inverse import Tracker
        a, y = response.numpy(), data.numpy()
        if self.frame.index == 0:
            self.tracker = Tracker(a,y,groups,active,faults)
        result = self.tracker.append(a,y,self.gradient,self.fields,self.frame,faults)
        return tuple(torch.from_numpy(x) for x in result)
