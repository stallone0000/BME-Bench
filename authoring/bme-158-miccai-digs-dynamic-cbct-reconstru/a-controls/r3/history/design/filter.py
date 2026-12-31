        # Stabilize quantum noise before denoising overlapping cosine patches.
        # The highest mixed difference rejects locally linear trends.
        if self.mix.sum() > 0:
            from scipy.ndimage import uniform_filter
            from scipy.fft import dct
            root = np.exp(-.5*line)
            lap = convolve(root, np.outer([1,-2,1], [1,-2,1])/6, mode="mirror")
            noise = max(1e-6, np.median(abs(lap))/.6745)
            n = 4
            basis = dct(np.eye(n), axis=0, norm='ortho')
            transform = np.kron(basis, basis)
            patches = np.lib.stride_tricks.sliding_window_view(
                np.pad(root, n-1, mode="reflect"), (n,n))
            coeff = patches.reshape(-1,n*n) @ transform.T
            # Continuous attenuation of small AC coefficients.
            ac = coeff[:,1:]
            scaled = (ac/(1.95*noise))**2
            ac *= 1 - 1/(1+scaled*scaled)
            filtered = (coeff @ transform).reshape(patches.shape)
            h,w = root.shape
            clean = sum(filtered[i:i+h,j:j+w,n-1-i,n-1-j]
                        for i in range(n) for j in range(n))/(n*n)
            line = -2*np.log(clean.clip(.02,1))
            line[uniform_filter(line, size=3) < noise] = 0
