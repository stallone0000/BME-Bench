    def plan(self, S, H, W):
        from .course import schedule

        c = self.case
        # Nominal independent plan for each commissioned window, no feedback.
        static = {k:v for k,v in c.items() if k not in
                  ('transfer','step','delivered','predicted','squares','predicted_squares')}
        unit = c["rx"] / c["fractions"]
        static.update(fractions=1, rx=unit, windows=c["windows"][[c["step"]]],
                      max_gy=c["max_gy"]/c["fractions"], mean_gy=c["mean_gy"]/c["fractions"])
        return np.clip(schedule(static, S.toarray()+H@W)[0]*unit, 0, c["cap"])
