from eeg.inference import identify, trajectory
from phantom import generate
import numpy as np
for j in range(10):
    r, G, x, label = generate(7,j,1349821761)
    H = (r['leads'] @ np.column_stack([G, r['ocular']]))*r['amp'][:, None]
    offset, contact, clock, fault = identify(r,H)
    samples = trajectory(r,H,offset,contact,24)
    clean = (samples*np.repeat(r['amp'], 16, axis=0)[...,None])[:, :G.shape[1]]
    pred = G@clean.transpose(2,1,0)
    ix = np.unravel_index(np.abs(pred).argmax(),pred.shape)
    print(j, np.abs(x).max(), np.abs(pred).max(),x[ix[1:]],pred.mean(0)[ix[1:]], np.abs(samples).max())
