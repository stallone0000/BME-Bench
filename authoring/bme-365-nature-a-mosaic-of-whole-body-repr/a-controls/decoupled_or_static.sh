sed -i '/# Extension point/q' population.py
cat >> population.py <<'PY'
    def epochs(self, tx, block, cue):
        from scipy.ndimage import gaussian_filter1d
        rate = np.where(tx>=0, np.minimum(tx,5)*50.,np.nan)
        for k in np.unique(block):
            a = rate[block==k]
            rate[block==k] -= np.nansum(a,(0,1))/np.maximum(1,np.isfinite(a).sum((0,1)))
        rate = gaussian_filter1d(np.nan_to_num(rate),4,axis=1)
        raw = np.array([rate[(block//4==f)&(cue==j),28:68].mean(0)
                        for f in range(2) for j in range(16)])
        return raw.reshape(2,2,8,40,64),cue

    def resolve(self, parts, cue):
        x = parts.sum(1).clip(-32,32)
        return np.eye(16)[cue], np.full(len(cue),16.), x-x.mean((1,2),keepdims=True)
PY
