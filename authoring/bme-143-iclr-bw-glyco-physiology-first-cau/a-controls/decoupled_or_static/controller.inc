    def infuse(self, inp, estimates):
        p = self.phys
        g, h, q = estimates
        rate = p.u_basal + (h - 122.0) / (58.0 * p.isf_0)
        if g < 92.0 or q < 80.0:
            return 0.0
        return float(min(48.0 / (5.0 * p.isf_0), max(0.0, rate)))
