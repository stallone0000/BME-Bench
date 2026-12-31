def rank(t, phase, features, hint, history, scores):
    age = np.array([t - i for i, p, x, c in history])
    gap = np.array([abs(phase - p) for i, p, x, c in history])
    close = np.minimum(gap, 1 - gap)
    return (
        scores
        + 10 * (age == t)
        + 6 * (age == 1)
        + 2 * (age == 2) * (t <= 16)
        - 5 * close
        - 0.09 * (age < 6)
    )


def eviction(t, phase, contours, logit, history, similarity):
    ages = np.array([t - i for i, p, x, c in history])
    gaps = np.array([abs(p - phase) for i, p, x, c in history])
    quality = np.array([q for i, p, x, q in history])
    distance = np.minimum(gaps, 1 - gaps)
    priority = similarity + 1.6 * (distance < 0.049) + ages * 0.09 - 0.13 * quality
    priority[(ages == t) | (ages <= 2)] -= 100
    return priority, logit + 6
