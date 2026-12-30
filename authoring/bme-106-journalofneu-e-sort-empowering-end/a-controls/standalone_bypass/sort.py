"""Independent clip sorter. No edits to the integrated workspace."""
import numpy as np

def sort(examples, centers, clips):
    bank = examples[:,:,19:79].mean(1).reshape(len(examples),-1)
    bank /= np.linalg.norm(bank,axis=1,keepdims=True)
    events = []
    for t,clip in zip(centers,clips):
        samples = np.stack([clip[j:j+60].flatten() for j in range(3,36)])
        sim = samples@bank.T/np.maximum(1e-6,np.linalg.norm(samples,axis=1)[:,None])
        p,u = np.unravel_index(sim.argmax(),sim.shape)
        if sim[p,u]>.32:
            events.append((int(t+p-16),int(u)))
    return events

if __name__ == '__main__':
    x = np.zeros((96,16),'f')
    x[47:50,1] = -100
    assert sort(x[None,None],np.array([100]),x[None])==[(100,0)]
