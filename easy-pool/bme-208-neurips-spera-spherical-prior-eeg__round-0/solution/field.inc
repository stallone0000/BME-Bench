    def lead_field(self, xyz, poles):
        import numpy as np
        data = torch.as_tensor(np.vstack([xyz, poles]))
        c = len(xyz)
        a = self(data[None])[0, :c, c:].detach().double()
        return ((a-a.mean(0))/a.std(0, correction=0)).numpy()
