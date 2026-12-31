def observations(video, memory):
    """Center the clip and retain its orthonormal cosine coefficients."""
    from scipy.fft import dct

    samples = np.asarray(video, dtype=np.float64).reshape(300, 30)
    samples = samples - samples.mean(axis=0)
    return samples, dct(samples, axis=0, norm="ortho"), video
