    # Extension point
    def adjoint(self, channel_idx, region_idx):
        fine = self.fine_grade_spatial_filters.detach().numpy()
        coarse = self.coarse_grade_spatial_filters.detach().numpy()
        idx = region_idx.numpy()
        fields = fine[channel_idx.numpy()-1].copy()
        keep = idx > 0
        groups = idx[keep]
        fields[keep] += coarse[groups-1]/np.bincount(groups)[groups,None]
        return fields

    def recover(self, eeg, visible, fields, dynamics, sigma):
        from threadpoolctl import threadpool_limits
        from scipy import linalg
        with threadpool_limits(limits=1, user_api="blas"):
            return self._inverse(eeg, visible, fields, dynamics, sigma)

    def _inverse(self, eeg, visible, fields, dynamics, sigma):
        # Noise-weighted static inverse with an unknown common reference.
        h = np.column_stack([fields, np.ones(len(eeg))])
        z = np.zeros((8, eeg.shape[1]))
        for j, mask in enumerate(visible.T):
            x = h[mask]/sigma[mask,None]
            block = slice(20*j, 20*j+20)
            y = eeg[mask,block]/sigma[mask,None]
            z[:,block] = np.linalg.solve(x.T@x+np.diag([.08]*8+[.001]),x.T@y)[:-1]
        return z
