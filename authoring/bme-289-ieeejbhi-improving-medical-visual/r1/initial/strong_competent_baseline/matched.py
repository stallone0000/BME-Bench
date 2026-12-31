from scipy.ndimage import gaussian_filter


def matched(images, f):
    # Fourier rib regression, followed by local contrast subtraction.
    img, _ = clean(images)
    img -= gaussian_filter(img, (0, 4, 4))
    n = len(f) * 4
    init = f.reshape(-1, 6)
    x, y, w, h, t, a = init.T[:, :, None, None]
    grid = np.arange(-10, 11)
    dy, dx = np.meshgrid(grid, grid, indexing="ij")
    c, s = np.cos(t), np.sin(t)
    d = ((c * dx + s * dy) / w) ** 2 + ((c * dy - s * dx) / h) ** 2
    idx = np.rint(init[:, :2]).astype(int)
    roi = np.pad(img, ((0, 0), (18, 18), (18, 18)), mode="reflect")
    j = np.arange(3, 34)
    win = roi[
        np.arange(n)[:, None, None] // 4,
        idx[:, 1, None, None] + j[:, None],
        idx[:, 0, None, None] + j,
    ]
    sig = np.maximum(0.016, np.median(abs(win), axis=(1, 2)) * 1.4826)
    # Normalized matched response including the high-pass attenuation.
    crops = np.lib.stride_tricks.sliding_window_view(win, (21, 21), axis=(1, 2))
    dy, dx = np.mgrid[-5:6, -5:6]
    dist = (dx + idx[:, 0, None, None] - x) ** 2 + (dy + idx[:, 1, None, None] - y) ** 2
    scores = []
    amplitudes = []
    scales = [0.84, 1.0, 1.19]
    for scale in scales:
        kernel = np.exp(-0.5 * d / scale**2)
        filt = kernel - gaussian_filter(kernel, (0, 4, 4), mode="constant")
        energy = (kernel * filt).sum((1, 2), keepdims=True)
        noise = (
            np.sqrt((filt * filt).sum((1, 2), keepdims=True))
            * sig[:, None, None]
            / energy
        )
        amp = np.einsum("nxyij,nij->nxy", crops, kernel) / energy
        var = noise**2 + (0.21 * a) ** 2
        fit = (amp - a) ** 2 / var
        score = 0.5 * (
            (amp / noise) ** 2
            - fit
            - np.log(var / noise**2)
            - dist / 1.55**2
            - (np.log(scale) / 0.14) ** 2
        )
        scores.append(np.where(amp > 0, score, -1e3))
        amplitudes.append(a + (amp - a) * (0.21 * a) ** 2 / var)
    ss = np.stack(scores, axis=1)
    i = np.arange(n)
    k, r, b = np.unravel_index(ss.reshape(n, -1).argmax(1), ss.shape[1:])

    def refine(l, u):
        mid = ss[i, k, r, b]
        return np.clip(0.5 * (u - l) / (2 * mid - u - l).clip(0.001), -0.5, 0.5)

    ox = refine(ss[i, k, r, (b - 1).clip(0)], ss[i, k, r, (b + 1).clip(max=10)])
    oy = refine(ss[i, k, (r - 1).clip(0), b], ss[i, k, (r + 1).clip(max=10), b])
    out = init.copy()
    out[:, :2] = idx + np.stack([b + ox - 5, r + oy - 5], 1)
    out[:, 2:4] *= np.array(scales)[k, None]
    out[:, 5] = np.clip(
        np.stack(amplitudes, axis=1)[i, k, r, b], 0.55 * init[:, 5], 1.5 * init[:, 5]
    )
    offset = np.sum((out[:, :2] - init[:, :2]) ** 2, axis=1)
    diff = (out[:, 5] / init[:, 5] - 1) ** 2
    confidence = np.minimum((ss[i, k, r, b] - 4) / 2, 4 - offset / 6 - diff / 0.09)
    return out.reshape(f.shape), expit(confidence).reshape(f.shape[:2])


def propose(cal_images, cal_reports, images, reports):
    prior = predict(reports, calibrate(cal_images, cal_reports))
    return encode(*matched(images, prior), prior)
