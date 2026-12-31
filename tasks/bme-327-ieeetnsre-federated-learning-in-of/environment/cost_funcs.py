import numpy as np

def gradient_cost_l2(F, D, V, alphaD=0.0001, alphaE=1e-06, Nd=2, Ne=64, flatten=True):
    D = np.reshape(D, (Nd, Ne))
    Vplus = V[:, 1:]
    if flatten:
        return (2 * (D @ F - Vplus) @ F.T * alphaE + 2 * alphaD * D).flatten()
    else:
        return 2 * (D @ F - Vplus) @ F.T * alphaE + 2 * alphaD * D

def cost_l2(F, D, V, alphaD=0.0001, alphaE=1e-06, Nd=2, Ne=64, return_cost_func_comps=False):
    D = np.reshape(D, (Nd, Ne))
    Vplus = V[:, 1:]
    term1 = alphaE * np.linalg.norm(D @ F - Vplus) ** 2
    term2 = alphaD * np.linalg.norm(D) ** 2
    cost = term1 + term2
    if return_cost_func_comps:
        return (cost, term1, term2)
    else:
        return cost
