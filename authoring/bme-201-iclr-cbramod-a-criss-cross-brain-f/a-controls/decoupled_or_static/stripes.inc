    def pullback(self, embedded, probes):
        result = []
        for part in probes.split(12):
            x = embedded.expand(len(part),-1,-1,-1).clone().requires_grad_()
            result.append(torch.autograd.grad(self(x),x,part)[0])
        return torch.cat(result)
