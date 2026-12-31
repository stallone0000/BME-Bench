"""One interface test with no accuracy assertions."""
import numpy as np
from normalization import FoldStandardizer
from losses import HierarchyConsistencyLoss
from model import evaluate, frozen

t = np.arange(100)*2*np.pi/100
a = np.column_stack([np.sin(t), np.cos(t), 1.5*np.cos(2*t)])
stride = np.tile(np.c_[a+[0,0,9.81],a,.2*a],(1,4))
walk = np.tile(stride,(2,1))
walk[90,2] = np.nan
out = FoldStandardizer().restore(stride,walk)
assert out.shape == walk.shape and np.isfinite(out).all()
heads = evaluate(frozen(), stride, out)
probs = HierarchyConsistencyLoss().reconcile(heads)
assert [p.shape for p in probs] == [(1,2),(1,3),(1,8)]
print("Interface OK")
