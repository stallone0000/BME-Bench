        # Recover missing shared charge with an iterative discrete harmonic
        # extension, before updating the lag stores.
        if invalid.any():
            from scipy.ndimage import convolve
            kernel = np.array([[0,1,0],[1,0,1],[0,1,0]],float)/4
            for _ in range(8):
                flux[invalid] = convolve(flux, kernel, mode="mirror")[invalid]
