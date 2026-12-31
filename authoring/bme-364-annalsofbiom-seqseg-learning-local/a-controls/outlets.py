
from scipy import ndimage as nd


def get_next_points(tree, segmentation, patches, meta):

    shape = np.asarray(meta['shape'][::-1])
    c, obs = patches[-1]
    h = meta['half']
    # Trace the feeding body through the patch to its outlet cross sections.
    field = nd.gaussian_filter(.68*obs[0]+.32*obs[1], .53)
    labels, _ = nd.label(field>.35)
    shell = np.max(np.abs(np.indices(field.shape)-h),axis=0)==h-2
    # Allow multiple local exits on a common face even when their
    # cross sections coalesce. Keep weaker disconnected leads for retry.
    peak = nd.maximum_filter(np.where(shell,field,0),5)
    for p in np.argwhere(shell & (field==peak) & (field>.457)):
        d = c + (p[::-1]-h)
        if np.any((d<0)|(d>=shape)):
            continue
        idx = tuple(p)
        connected = labels[idx] == labels[h,h,h]
        rad = float((field[idx]-.3)*5)
        tree.potential_branches.append(dict(radius=rad*(1 if connected else .84),
                                            point=d, parent=len(patches)-1))
    tree.sort_potential_radius()
    used = np.array([p for p,_ in patches])
    while tree.potential_branches:
        candidate = tree.potential_branches.pop(0)
        dest = candidate['point']
        if np.abs(used-dest).max(1).min()>=h-4:
            return candidate['parent'], dest, candidate['radius']
    return None
