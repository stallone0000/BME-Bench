import logging
import numpy as np
from skimage.transform import estimate_transform, warp

def reg_img_stack(images, coords, target_coords):
    """Registration for stacked images

    Args:
        images (list): Input data, where each sample in shape (n_phases, dim1, dim2).
        coords (array-like): Coordinates for registration, shape (n_samples, n_landmarks * 2).
        target_coords (array-like): Target coordinates for registration.

    Returns:
        list: Registered images, each sample in the list in shape (n_phases, dim1, dim2).
        array-like: Maximum distance of transformed source coordinates to destination coordinates, shape (n_samples,)
    """
    n_samples = len(images)
    if n_samples != coords.shape[0]:
        error_msg = "The sample size of images and coordinates does not match."
        logging.error(error_msg)
        raise ValueError(error_msg)
    n_landmarks = int(coords.shape[1] / 2)

    target_coords = target_coords.reshape((n_landmarks, 2))
    max_dist = np.zeros(n_samples)
    for i in range(n_samples):
        src_coord = coords[i, :]
        src_coord = src_coord.reshape((n_landmarks, 2))
        idx_valid = np.isnan(src_coord[:, 0])
        tform = estimate_transform(ttype="similarity", src=src_coord[~idx_valid, :], dst=target_coords[~idx_valid, :])
        # forward transform used here, inverse transform used for warp
        src_tform = tform(src_coord[~idx_valid, :])
        dists = np.linalg.norm(src_tform - target_coords[~idx_valid, :], axis=1)
        max_dist[i] = np.max(dists)
        n_phases = len(images[i])
        for j in range(n_phases):
            src_img = images[i][j].copy()
            warped = warp(src_img, inverse_map=tform.inverse, preserve_range=True)
            images[i][j] = warped

    return images, max_dist


def mask_img_stack(images, mask):
    """Masking stacked images by a given mask

    Args:
        images (list): Input image data, where each sample in shape (n_phases, dim1, dim2).
        mask (array-like): mask, shape (dim1, dim2).
    Returns:
        list: masked images, each sample in the list in shape (n_phases, dim1, dim2).
    """
    n_samples = len(images)
    for i in range(n_samples):
        n_phases = len(images[i])
        for j in range(n_phases):
            images[i][j] = np.multiply(images[i][j], mask)

    return images


def project(fc, sa, modes):
    # Both views are batches with a leading sample dimension.
    x_train1, x_train2 = fc, sa
    x_train=np.concatenate([x_train1,x_train2],axis=1)
    x_train = np.concatenate([x_train[i].reshape((1,) + x_train[i].shape) for i in range(len(x_train))], axis=0)
    return np.einsum('ntij,tk,ip,jq->nkpq', x_train, *modes, optimize=True)


def register(data, pose):
    z = np.fft.ifft2(data['k'], norm='ortho').real.copy()
    for v in range(2):
        dst = data['anchors'][v]
        a,b,x,y = pose[v].reshape(-1,4).T
        linear = np.stack([a,b,-b,a],axis=1).reshape(-1,2,2)
        src = (dst-23.5) @ linear + np.stack([x,y],axis=1)[:,None] + 23.5
        stacks = z[v].reshape(-1,1,48,48)
        reg_img_stack(stacks, src.reshape(-1,6), dst)
        mask_img_stack(stacks, data['roi'])
    return z
