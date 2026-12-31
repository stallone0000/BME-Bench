def observations(video, memory):
    x = video.reshape(300,30)
    return np.cov(x.T)
