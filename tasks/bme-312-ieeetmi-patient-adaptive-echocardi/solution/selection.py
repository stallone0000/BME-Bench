import numpy as np
from scipy.ndimage import gaussian_filter1d


class Selector:
    def __init__(self, width, n_actions):
        self.x = x = np.arange(width)
        self.d = abs(x[:,None]-x)
        self.history = []
        self.last = None
        self.gaps = np.arange(5,16)
        self.prev = x[:,None]-self.gaps
        self.left = np.maximum(self.prev,0)
        self.k = n_actions

    def sample(self, particles, entropy, current_lines, seed):
        x = self.x
        self.history = (self.history+[self.d[current_lines].min(0)])[-2:]
        age = np.minimum(np.min(self.history,0),4)
        frame = particles.mean(0)
        var = np.var(particles,axis=0).sum(0)
        info = entropy.sum(0) + 20*var
        explore = .35*info/max(.01,info.mean())
        w = np.gradient(frame,axis=1)**2
        if self.last is not None:
            w += .24*(frame-self.last)**2
        self.last = frame
        edge = w.sum(0)
        sal = gaussian_filter1d(edge/max(edge.mean(),1e-12),.72)
        gain = (self.d<=3)@sal
        # Price the refresh error of each intervening sector, including both tails.
        cost = np.minimum(self.d,age)**2
        prefix = np.pad(np.cumsum(cost,axis=1),((0,0),(1,0)))
        mid = (x[:,None]+self.left)//2 + 1
        refresh = (prefix[self.left,mid]-prefix[self.left,self.left]
                   +prefix[x[:,None],x[:,None]]-prefix[x[:,None],mid])
        penalty = .115*refresh + .075*(self.gaps-8)**2
        penalty[self.prev<0] = np.inf
        start = explore-.115*prefix[x,x]-.08*(x-3)**2
        start[x>7] = -np.inf
        # State = number of reference slots spent, mode of last line, last index.
        score = np.full((5,2,len(x)), -np.inf)
        score[0,0] = start
        score[1,1] = start+gain
        backs = []
        for _ in range(1,self.k):
            vals = score[:,:,self.left]-penalty
            vals = vals.transpose(0,2,1,3).reshape(5,len(x),-1)
            bp = vals.argmax(-1)
            regular = vals.max(-1)
            vals[:,:,len(self.gaps):len(self.gaps)+2] = -np.inf
            hp = vals.argmax(-1)
            precise = vals.max(-1)
            backs.append((bp,hp))
            score[:,0] = regular+explore
            score[1:,1] = precise[:-1]+gain+explore
        end = .115*(prefix[:,-1]-prefix[x,x])+.08*(x-92)**2
        end[x<88] = np.inf
        mode,j = np.unravel_index(np.argmax(score[4]-end),(2,len(x)))
        out = [[],[]]
        used = 4
        for back in reversed(backs):
            out[mode].append(j)
            used -= mode
            mode,k = divmod(back[mode][used,j],len(self.gaps))
            j -= self.gaps[k]
        out[mode].append(j)
        return np.array(out[1]+out[0])
