def observations(video, memory):
    from scipy.fft import dct
    x = video.reshape(300,30)
    # Match a domain independent of activity using robust noise
    # descriptors from the incoherent complement.
    s = x.T @ x/300
    u = np.linalg.eigh(s)[1][:, :-5]
    desc = np.log(np.maximum(np.diag(u @ (u.T @ s @ u) @ u.T), .001))
    bank = memory.setdefault('bank', [])
    def dist(old):
        return np.mean(abs(desc-old[0]))
    rec = min(bank, key=dist, default=None)
    if rec is None or dist(rec) > .4:
        rec = [desc, []]
        bank.append(rec)
    rec[1].append(dct(x, axis=0, norm='ortho'))
    return rec[1]
