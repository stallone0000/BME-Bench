def readout(features, state):
    from scipy.special import expit
    prob, atlas, labels = state
    # Independent morphological evidence in the calibrated descriptor space.
    f = erp_agnostic_feature_extractor(torch.from_numpy(normalize_batch_ts(atlas)),200.)
    a = f.numpy().reshape(len(atlas),-1)
    mu = a.mean(0)
    scale = a.std(0)+1.e-4
    z = np.clip((a-mu)/scale,-4,4)
    q = np.clip((features.reshape(-1,a.shape[1])-mu)/scale,-4,4)
    bias = labels.mean()
    w = z.T @ np.linalg.solve(z@z.T+55*np.eye(len(z)),labels-bias)
    morph = expit((q@w+bias-.5)*7).reshape(prob.shape)
    return prob*.88 + morph*.12
