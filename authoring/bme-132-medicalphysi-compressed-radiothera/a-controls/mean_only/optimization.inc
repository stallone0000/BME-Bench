    def plan(self, S, H, W):
        from .course import schedule
        c = self.case
        return schedule(c, S.toarray()+H@W)[0]*(c['rx']/c['fractions'])
