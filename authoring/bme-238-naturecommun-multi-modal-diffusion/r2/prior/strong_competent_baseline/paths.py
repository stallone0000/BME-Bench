import numpy as np

def trajectories(block, rna, atac, cr, ca):
    sr = (block.trans_rna.weight.flatten() @ block.v_atac.weight.flatten()).item()
    sa = (block.trans_atac.weight.flatten() @ block.v_rna.weight.flatten()).item()
    base = np.stack((rna, atac), axis=1)
    coeff = np.array([cr, ca, sr, sa])
    c = coeff[:2,None,None,None]
    s = coeff[2:,None,None]
    inputs, outputs, variances = [], [], []
    carry = np.zeros((2,3,rna.shape[1]))
    for anchor in base:
        x = anchor[:,None] + carry
        key = x[::-1,:,None,:]
        mass = np.exp(c*x[:,:,:,None]*key)
        p = mass / mass.sum(-1,keepdims=True)
        mean = (p*key).sum(-1)
        y = x + s*mean
        var = (p*(key-mean[...,None])**2).sum(-1)
        inputs.append(x)
        outputs.append(y)
        variances.append(var)
        carry = 1.15*np.tanh(y-anchor[:,None])
        carry[0,1] = carry[1,2] = 0.
    return base, coeff, np.array(inputs), np.array(outputs), np.array(variances)
