    def calibrate(self, case, kernel):
        from inverse import recover, Tracker
        if case['epoch'] == 0:
            d,a = recover(case,kernel)
            self.tracker = Tracker(d,a)
            return d,a
        return self.tracker.advance(case,kernel)
