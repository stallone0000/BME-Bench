    # Extension point
    def adjoint(self, channel_idx, region_idx):
        # Independent electrode-only calibration used by the standalone decoder.
        return self.fine_grade_spatial_filters.detach().numpy()[channel_idx.numpy()-1].copy()

    def recover(self, eeg, visible, fields, dynamics, sigma):
        from offline import recover
        neg, frac = self.front_end[:2]
        montage = fields-frac[:,None]*fields[neg]
        return recover(eeg, visible, montage, dynamics, sigma)
