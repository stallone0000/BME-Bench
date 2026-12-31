"""Unimodal, centered cosine matching with one-to-one assignment."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def link(pilot,target):
    b,n = target["answer"].shape[:2]
    def vectors(k):
        v = target[k].astype(float).reshape(b,n,-1)
        v -= v.mean(axis=1,keepdims=True)
        return v / np.maximum(1e-10,np.linalg.norm(v,axis=-1,keepdims=True))
    s = vectors("preview") @ vectors("archive").transpose(0,2,1)
    return np.array([np.eye(n)[linear_sum_assignment(-m)[1]] for m in s])
