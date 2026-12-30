        import numpy as np
        # Correct by separately measured controls, then smooth with a fixed prior.
        p = counts/counts.sum(1,keepdims=True)
        gain = (standard+3)/(standard.sum(1,keepdims=True)*reference.mean(0)+3)
        p = p / gain[block] * np.exp(-track[:,None]*axis*.65)
        p /= p.sum(1,keepdims=True)
        p = np.maximum(p-tracer[:,None]*(empty/empty.sum(1,keepdims=True))[block],0.)
        p = p/p.sum(1,keepdims=True)
        nearest = (np.sqrt(p)@np.sqrt(reference.T)).argmax(1)
        return .5*(p+reference[nearest]), np.zeros((len(p),4,24))
