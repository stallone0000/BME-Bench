"""Binding and target-specific edge extraction."""
import numpy as np

def cosine_similarity_0(X):
    A=X.T/((X**2).sum(axis=1)**(1/2)+((X**2).sum(axis=1)**(1/2)).mean()/1000000)
    return np.dot(A.T,A)


def network(net, AA0, t):
    temps = list(net.parameters())[0]
    corr_matrix = cosine_similarity_0(temps.detach().numpy().T)
    corr_matrix = corr_matrix[:t,t:]
    temps=np.abs(AA0).mean(axis=0)
    zscored_arr = np.nan_to_num(temps, nan=0.0)
    return corr_matrix, zscored_arr[:t], zscored_arr[t:]


# EDIT BELOW
def contributions(net, query):
    """Return signed TF and RE contributions, one row per query."""
    raise NotImplementedError
