    def plan(self, S, H, W):
        from .course import schedule

        c = self.case
        unit = c["rx"] / c["fractions"]
        command = schedule(c, S.toarray() + H @ W)[0] * unit
        return np.clip(command, 0.0, c["cap"])
