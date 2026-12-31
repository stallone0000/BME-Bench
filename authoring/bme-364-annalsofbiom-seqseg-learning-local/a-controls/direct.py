"""Standalone full-scan region grower."""
from scipy import ndimage as nd
def predict(early, late, seed):
    labels,n = nd.label(nd.gaussian_filter(.7*early+.3*late,.6)>.44)
    k = labels[tuple(seed[::-1])]
    return (labels==k)&(k!=0)
