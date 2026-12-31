
    def reconstruct(self, merged):
        from scipy.signal import stft, istft
        fs = self.records[0]['fs']
        normals = np.stack([r['normal'] for r in self.records])
        direction = np.linalg.svd(normals)[2][-1]
        joint = merged.iloc[0, :12].to_numpy(float).reshape(3, 4)
        traces = []
        for r in self.records:
            v = r['w']
            p = direction - (direction @ v)*v
            traces.append(r['band'] @ p / max(p@p, .18))

        n = fs * 2
        kw = dict(fs=fs, nperseg=n, noverlap=n-fs//10, nfft=n*2)
        f, _, spec = stft(np.array(traces), **kw)
        amp = np.abs(spec)
        # Find the common oscillation using capped activity votes.
        region = (f >= 3.65) & (f <= 6.6)
        strength = np.mean(np.minimum(amp, .24)**1.6, axis=-1)
        reliability = np.clip(1.4 / np.linalg.norm(joint, axis=1), .65, 1)
        votes = strength / (strength.max(axis=1, keepdims=True)+.001)
        base = f[np.argmax((votes.T @ reliability)*region)]
        dist = (f - base)[None, :, None]
        noise = np.median(amp[:, region], axis=(1, 2), keepdims=True)
        floor = np.clip(3.1*noise, .049, .075)
        peak = (amp * np.exp(-.5*(dist/.52)**2)).max(axis=1, keepdims=True)
        gate = 1 / (1+(floor / (peak+1e-8))**6)
        gate = gate / (1 + (dist/.97)**8)
        _, trace = istft(spec * gate, **kw)
        out = trace[:, :len(traces[0]), None] * direction * 1.035
        return out / np.maximum(1, np.linalg.norm(out, axis=-1, keepdims=True)/1.35)
