        # Estimate the quantum noise in a variance-stabilized domain. Smooth
        # unsupported curvature while protecting edges in either direction.
        if self.mix.sum() > 0:
            from scipy.ndimage import convolve, uniform_filter
            root = np.exp(-.5*line)
            lap = convolve(root, np.outer([1,-2,1], [1,-2,1])/6, mode="mirror")
            noise = max(1e-6, np.median(abs(lap))/.6745)
            low = gaussian_filter(root, .94, mode="mirror")
            high = root-low
            power = uniform_filter(high**2, size=3, mode="mirror")
            clean = low + high * np.clip(1 - noise**2/(power+1e-12), 0, 1)
            # Suppress positive bias at an air interface.
            line = -2*np.log(clean.clip(.02,1))
            line[uniform_filter(line, size=3) < 1.35*noise] = 0
