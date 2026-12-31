import numpy as np
from scipy.ndimage import gaussian_filter1d


class Selector:
    def __init__(self, width, n_actions):
        self.width = width
        self.n_actions = n_actions
        self.x = np.arange(width)
        self.gaps = np.arange(5,16)
        self.prev = self.x[:,None]-self.gaps
        self.dist = abs(self.x[:,None]-self.x)
        self.cost = .004*(self.gaps-8)**2

    def line_variance(self, particles):
        pixelwise_variance = np.var(particles, axis=1)  # [batch_size, height, width]
        linewise_variance = np.sum(pixelwise_variance, axis=1)  # [batch_size, width]
        return linewise_variance[0]

    def sample(self, particles, entropy, current_lines, seed):
        frame = particles.mean(0)
        edge = (np.gradient(frame,axis=1)**2).sum(0)
        info = entropy.sum(0) + 20*self.line_variance(particles[None])
        weight = gaussian_filter1d((edge/max(edge.mean(),1e-12))**2,1.35)
        gain = (self.dist<=2)@(weight/max(weight.mean(),1e-12))
        gain += .36 * info/max(.01,info.mean())
        # Jointly price coverage gaps and predicted information.
        score = np.where(self.x<=7,gain-.08*(self.x-4)**2,-np.inf)
        history = []
        for k in range(1,self.n_actions):
            t = np.where(self.prev>=0,score[self.prev]-self.cost,-np.inf)
            history.append(self.prev[self.x,t.argmax(1)])
            score = gain+t.max(1)
        indices = [np.argmax(np.where(self.x>=88,score-.08*(self.x-91)**2,-np.inf))]
        for back in history[::-1]:
            indices.append(back[indices[-1]])
        return np.array(indices[::-1])
