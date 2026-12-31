        from scipy.optimize import minimize_scalar
        y = torch.from_numpy(labels)
        s = torch.from_numpy(score)
        def fn(b):
            return self(s*b, y).item()
        b = minimize_scalar(fn, bounds=(.25,2.), method="bounded",
                            options={"xatol":1e-8}).x
        e, t = labels.T
        mass = self.get_R_matrix(y[:,1]).to(s) @ torch.exp(s*b)
        increments = e / mass.numpy()
        return b, np.array([increments[t<=u].sum() for u in (12,36,60)])
