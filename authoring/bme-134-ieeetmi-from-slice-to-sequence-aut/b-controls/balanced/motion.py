    # Project each track off its intercept and slope, then solve for
    # shared translations with minimum norm in the two gauge directions.
    design=[]
    residual=[]
    for track in series:
        if len(track)<3: continue
        z=track[:,0].astype(int)
        line=np.stack([np.ones(len(z)),z],axis=1)
        projector=np.eye(len(z))-line@np.linalg.pinv(line)
        design.append(projector@np.eye(18)[z])
        residual.append(projector@((track[:,1:3]+track[:,3:5])/2))
    motion=np.linalg.lstsq(np.vstack(design),np.vstack(residual),rcond=1e-8)[0]
    offsets=motion[history[:,0].astype(int)]
    line=np.stack([np.ones(k),t],axis=1)
    center=offsets+line@np.linalg.lstsq(line,center-offsets,rcond=None)[0]
