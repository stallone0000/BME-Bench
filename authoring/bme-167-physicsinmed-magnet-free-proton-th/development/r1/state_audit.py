"""Closed-form checks independent of optimizer and physical unit-column generator."""
import numpy as np
from ref_engine import compute_case_metrics
# Two paths separate after the root. Two cooling intervals with decay 1/2.
# Pulses in the same pass on opposite branches have equal absolute end times.
n = 5
c = dict(lab=np.arange(3), live=np.array([[1,1,0,1,0],[1,0,1,0,1]]),
         stage=np.array([0,1,1,2,2]), origin=np.log(2)*28000*np.array([0,1,1,2,2]),
         gates=np.tile([[0,200]],(n,1)), delay=np.tile([[0,130]],(n,1)),
         dwell=np.ones(n)*73,ranges=np.tile([[64,70]],(n,1)),
         loss=np.array([[11,4],[12,5],[13,3],[14,1],[15,2]]))
ids=np.arange(n)*4+3
b=np.full((2,n*4,3),999.)
b[0,ids[[0,1,3]]]=[[3,1,2],[4,2,3],[2,0,1]]
b[1,ids[[0,2,4]]]=[[4,2,1],[3,1,1],[4,1,3]]
m=compute_case_metrics(c,b,ids,np.ones(n))
np.testing.assert_equal(m['ref_doses'],[[9,3,6],[11,4,5]])
# Peaks 4 -> 7 -> 4.5 and 4 -> 5 -> 4.5.
np.testing.assert_allclose([m[k] for k in ('target','motion','distal','interim','heat',
                                           'max_target','max_distal','max_entrance','min_d95','min_v95')],
                           [1,1,np.sqrt(12.5),np.sqrt(7/36),7,11,4,6,9,0],rtol=1e-14)
# Moving the first daughter earlier changes both cooling and active range load.
ids[1]-=3
b[0,ids[1]]=b[0,ids[1]+3]
m=compute_case_metrics(c,b,ids,np.ones(n))
np.testing.assert_allclose(m['heat'],12+2*np.exp(330/28000),rtol=1e-14)
print("PASS: common ancestors, sibling exclusion, nonterminal heat peak, range, clock, interim, final and DVH")
