    def plan(self, S, H, W):
        from .course import schedule
        c = self.case
        B = S.toarray()+H@W
        x = schedule(c, B)[0]
        # Keep an explicit reserve for the current fraction's peak dose.
        peak = (B@(c['transfer']@x)).max()
        return x*min(1,1.265/max(peak,1e-12))*(c['rx']/c['fractions'])
