def _radial(rough, basis):
    # A material ray has an angle-dependent intercept and a slope
    # identical on opposite rays. Fit the angular terms independently
    # per frame, allowing center shifts and axial curvature.
    y,x = np.indices(rough.shape[1:],dtype=float)
    rows = []
    for frame,modes in zip(rough,basis.transpose(1,0,2,3)):
        cy,cx = np.unravel_index(frame.argmax(),frame.shape)
        dy,dx = np.gradient(frame.astype(float))
        for step in range(3):
            u,v = x-cx,y-cy
            radius = np.hypot(u,v)
            keep = (radius>6)&(radius<38)
            r = radius[keep]
            angle = np.arctan2(v[keep],u[keep])
            design = [np.ones_like(r), r]
            for k in range(1,13):
                for harmonic in (np.cos(k*angle),np.sin(k*angle)):
                    design.append(harmonic)
                    if k%2==0 and k<=6:
                        design.append(r*harmonic)
            design.extend([u[keep]**2*dy[keep],dx[keep],dy[keep]])
            D = np.stack(design,1)
            data = np.column_stack((frame[keep],modes[:,keep].T))
            fit = np.linalg.lstsq(D,data,rcond=None)[0]
            cx -= fit[-2,0]
            cy -= fit[-1,0]
        rows.append(data-D@fit)
    residual = np.vstack(rows)
    return residual.T@residual


