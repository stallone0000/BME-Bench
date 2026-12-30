    # Alternate clipped means to estimate additive row and column offsets.
    hu=hu.astype(float)
    base=np.median(hu)
    for _ in range(3):
        for axis in (0,1):
            delta=hu-base
            mask=np.abs(delta)<12
            hu-=np.sum(mask*delta,axis=axis,keepdims=True)/np.maximum(1,mask.sum(axis=axis,keepdims=True))
