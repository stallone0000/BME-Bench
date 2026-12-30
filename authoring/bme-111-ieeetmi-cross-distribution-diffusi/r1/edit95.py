from pathlib import Path
p = Path('leapCT.py')
s = p.read_text()
s = s.replace('from scipy.ndimage import convolve1d, gaussian_filter, gaussian_filter1d, maximum_filter','from scipy.ndimage import (\n    convolve1d, gaussian_filter, gaussian_filter1d, maximum_filter,\n)')
s = s.replace('from detector import Response\n','from detector import Response\n\n\n_PRIOR_STEPS = (0.28, 0.17, 0.09, 0.035)\n')
s = s.replace('        self.coverage = np.stack([','        ray_energy = np.stack([')
s = s.replace('''            for ray in self.response.rays
        ])''','''            for ray in self.response.rays
        ])
        self.coverage = ray_energy * self.support * (0.30 * (1. - 2. * self.h)**2)''')
s = s.replace('''        wx = 0.002 + strength / (1. + (horizontal / width)**2) / (1. + (edge_x / max(0.10, 3. * scale))**2)
        edge_y = maximum_filter(np.abs(vertical), size=(1, 3, 3))
        wy = 0.002 + strength / (1. + (vertical / width)**2) / (1. + (edge_y / max(0.10, 3. * scale))**2)''','''        edge_y = maximum_filter(np.abs(vertical), size=(1, 3, 3))
        edge_width = max(0.10, 3. * scale)
        wx = 0.002 + strength / ((1. + (horizontal / width)**2)
                                * (1. + (edge_x / edge_width)**2))
        wy = 0.002 + strength / ((1. + (vertical / width)**2)
                                * (1. + (edge_y / edge_width)**2))''')
s = s.replace('        pair_weight = (0.005 + 12.0 / (1. + (local_difference / pair_width)**2)**1.8)','        pair_weight = 0.005 + 12.0 / (1. + (local_difference / pair_width)**2)**1.8')
s = s.replace('''        regions = []
        if scale''','''        # Group well supported attenuation levels to constrain smooth
        # changes that could otherwise be explained by a channel offset.
        regions = []
        if scale''')
s = s.replace('            bins = np.linspace(0., 2.6, 521)','            bins = np.linspace(0., 2.6, 521)')
s = s.replace('''                levels = bins[peaks] + 0.0025''','''                levels = 0.5 * (bins[peaks] + bins[peaks + 1])''')
s = s.replace('                strength = (1.0 + 6. * np.minimum(1., local_edge.ravel() / 0.16))','                strength = 1.0 + 6. * np.minimum(1., local_edge.ravel() / 0.16)')
s = s.replace('''

        def regularize''','''
        def regularize''')
s = s.replace('''                result += prior_weight * self._image(self._image(image))''','''                result += prior_weight * self._blur(self._image(image)) * self.support''')
s = s.replace('''        target = 0. if reference is None else prior_weight * self._image(reference)
        return regularize, diag, target''','''        target = 0.
        if reference is not None:
            target = prior_weight * self._blur(reference * self.mask) * self.support
        return regularize, diag, target''')
s = s.replace('''            weight = self.weight / np.maximum(1., ratio) * np.exp(-np.minimum(40., (ratio / 2.3)**6))''','''            taper = np.exp(-np.minimum(40., (ratio / 2.3)**6))
            weight = self.weight * taper / np.maximum(1., ratio)''')
s = s.replace('''        coverage = self.coverage * (0.30 * (1. - 2. * self.h)**2)
        inverse_diag = 1. / (diag + coverage * self.support + 1e-4)''','''        inverse_diag = 1. / (diag + self.coverage + 1e-4)''')
s = s.replace('''        times = (0.72, 0.83, 0.91, 0.965)
        latest = self.prior_corrections[-1]
        previous = self.prior_corrections[-2]
        prediction = 0.85 * (latest + 0.5 * (latest - previous))
        return image - (1. - times[3]) * prediction''','''        latest = self.prior_corrections[-1]
        previous = self.prior_corrections[-2]
        prediction = latest + 0.5 * (latest - previous)
        smooth = gaussian_filter(prediction, (0., 1.4, 1.4))
        correction = 0.73 * prediction + 0.12 * smooth
        return image - _PRIOR_STEPS[3] * correction''')
s = s.replace('''            step_sizes = (0.28, 0.17, 0.09)
            self.prior_corrections.append((x - self.last_image) / step_sizes[stage - 1])''','''            displacement = (x - self.last_image) / _PRIOR_STEPS[stage - 1]
            self.prior_corrections.append(displacement)''')
s = s.replace('''        if stage == 3:
            for _ in range(7):''','''        if stage == 3:
            # Keep the regularized curvature while releasing most of
            # the tissue penalty on the update to reduce calibration bias.
            for _ in range(7):''')
p.write_text(s)