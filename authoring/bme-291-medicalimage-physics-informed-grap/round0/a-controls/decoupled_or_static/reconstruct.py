def reconstruct(data, corrected):
    # Fully developed parabolic profile transported along the lumen.
    j = data.section
    u = 2*(1-(data.uv**2).sum(1))
    u[data.wall] = 0
    w = u*(data.flux/np.bincount(j,data.area*u))[j]
    return np.c_[data.slope*w[:,None],w]@data.axes.T
