def review(features):
    from scipy.special import expit
    a,b,c = features['contacts']
    inv = a.conj()/(abs(a)**2+4)
    adj,far = b*inv,c*inv
    # Focal reversals support a local generator. Broad synchronous fields
    # and causal transients provide competing explanations.
    evidence = (-adj.real-.075)*9 - 6*np.maximum(far.real-.11,0)
    evidence += np.clip((.969-features['ratio'])*38,-6,2.8)
    evidence -= .12*np.maximum(features['impulse']-33,0)
    evidence -= np.maximum(7.5-abs(a),0)*.78
    evidence -= 1.05*np.maximum(18.8-features['fitted_width'].ravel(),0)
    evidence -= .30*np.maximum(abs(a)-22,0)
    # A large quadrature component on the far channel contradicts
    # a synchronous focal field. Bound reversal evidence at low SNR.
    evidence -= 3*np.maximum(abs(far.imag)-.21,0)
    evidence -= 4*np.maximum(-far.real-.22,0)
    evidence -= 9*np.maximum(-adj.real-.55,0)
    # Allow uncertainty in the adjacent gain but penalize departures from
    # a phase reversal when the distant contact also carries the carrier.
    mismatch = np.hypot(abs(adj+.32), abs(far))
    evidence += .12 - 3*np.maximum(mismatch-.32,0)
    evidence = np.minimum(evidence, 5-3*np.maximum(0, .8-abs(a)/10))
    p = expit(evidence)
    q = expit((features['spike']-3.5)*2)
    width = features['width']
    edges = np.rint(256+features['center']+width*np.array([-2,2]))
    return np.column_stack((p,q,edges,features['source']))
