"""Pack variable sites as consecutive windows for the count encoder."""
from types import SimpleNamespace
import numpy as np
from features import CountsFeatureEncoder
from labels import HaploidLabelScheme


def evaluate(obs, pos, paths, depths, k):
    n, h = len(paths), len(depths)
    b, width = n*h+1, len(pos)
    symbols = np.array(list('ACGTACGT***'))[obs]
    # Pack complete major families that contain at least one variable site.
    variable = np.any(symbols != symbols[0], axis=0)
    active = np.isin(pos[:,0], pos[variable,0])
    gapped = np.broadcast_to(symbols[0], (b,width)).copy()
    confidence = np.ones((b,width))
    scheme = HaploidLabelScheme()
    if active.any():
        coords = pos[active]
        major = coords[:,0]
        period = major[-1]-major[0]+1
        packed = np.empty(b*len(major), [('major','i4'),('minor','i4')])
        packed['major'] = (major + period*np.arange(b)[:,None]).ravel()
        packed['minor'] = np.tile(coords[:,1], b)
        region = SimpleNamespace(start=major[0], end=packed['major'][-1]+1,
                                 ref_name='tile')
        masks = np.zeros((b,len(obs)), dtype=np.float32)
        ranks = np.argsort(paths, axis=1)
        masks[:-1] = (ranks[:,None,:] < depths[None,:,None]).reshape(-1,len(obs))
        masks[-1] = 1
        observations = np.eye(11,dtype=np.float32)[obs[:,active],:10]
        raw = (masks @ observations.reshape(len(obs),-1)).reshape(-1,10)
        encoder = CountsFeatureEncoder()
        sample = encoder._post_process_pileup(raw, packed, region)
        probs = np.asarray(encoder.project(sample), dtype=np.float64)
        if (probs.shape != (len(raw),5) or not np.isfinite(probs).all()
                or probs.min()<0 or np.max(abs(probs.sum(1)-1))>1e-8):
            raise ValueError("Invalid label probabilities")
        sample.label_probs = probs
        decoded = scheme.decode_consensus(sample, with_gaps=True, dtype='U1')
        gapped[:,active] = decoded.reshape(b,-1)
        confidence[:,active] = probs.max(1).reshape(b,-1)
    scheme.paths = paths
    z, ids = scheme.compress(gapped.copy(), confidence.copy(), depths, k)
    return gapped, confidence, np.asarray(z), np.asarray(ids)
