            # Second-order contrasts largely reject the smooth spectral fields.
            # Normalize each channel/bin by its typical scatter, then pool
            # across sensors. Estimate both gain populations on a log scale.
            raw = power.astype(float)
            diff = np.abs(np.diff(raw,2,axis=2))
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                typical = np.nanmedian(diff,axis=(0,3),keepdims=True)
                level = np.nanmedian(diff/np.maximum(typical,1e-5),axis=(1,2,3))
            level = np.log(np.maximum(np.nan_to_num(level,nan=1.),1.e-4))
            centers = np.quantile(level,[.2,.8])
            for _ in range(6):
                lower = level < centers.mean()
                if not lower.any() or lower.all():
                    break
                centers = np.array([np.median(level[g]) for g in (lower,~lower)])
            if centers[1]-centers[0] > .29:
                ratio = np.exp(centers[0]-centers[1]).clip(.43,.63)
                power = raw / np.where(lower,ratio,1.)[:,None,None,None]
