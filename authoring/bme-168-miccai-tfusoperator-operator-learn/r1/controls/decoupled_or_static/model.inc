    def calibrate(self, case, kernel):
        from inverse import recover
        if case['epoch']==0:
            self.fixed=recover(case,kernel)
        return self.fixed
