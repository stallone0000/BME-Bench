def response(values, questions, prior):
    from .reader import read
    z, y, weights = read(values, questions, prior)
    centered = values - y[:, None, :]
    j = (weights[:, :, None] * centered).transpose(1, 2) @ centered[:, :, :4]
    return z, y, j
