    def transfer(self, pilot, mask, cotangent, basis):
        rows = []
        for part in cotangent.split(12):
            x = pilot.expand(len(part),-1,-1,-1).clone().requires_grad_()
            out = self.patch_embedding(x/100,mask.expand(len(part),-1,-1))
            rows.append(torch.autograd.grad(out,x,part)[0])
        return (torch.cat(rows).flatten(1) @ basis.flatten(1).T).double()

    def recover(self, response, data, sigma, active, faults, groups):
        from inverse import estimate
        return tuple(torch.from_numpy(x) for x in estimate(
            response.numpy(), data.numpy(), sigma, active, faults, groups))
