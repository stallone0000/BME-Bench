    def observe(self, frame):
        # Use the nominal geometry under the measured weight.
        self.set_loads((0.,0.,-frame.weight),(0.,0.,-1.))
        return self.shape(frame.encoder*.001, warm=True)[0]*1e3-frame.prior
