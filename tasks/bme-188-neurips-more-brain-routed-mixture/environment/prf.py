import numpy as np

def create_prf_matrix(prf_params, visual_field_size=425, vf_extent=10):
    """Create pRF design matrix K from notebook concept"""
    x = np.linspace(-vf_extent, vf_extent, visual_field_size)
    y = np.linspace(-vf_extent, vf_extent, visual_field_size)
    xx, yy = np.meshgrid(x, y)

    # Convert polar to Cartesian coordinates for all voxels at once
    angles = np.deg2rad(prf_params['angle'])
    ecc = prf_params['ecc']
    x_centers = ecc * np.cos(angles)
    y_centers = ecc * np.sin(angles)

    # Create Gaussian PRFs for all voxels simultaneously
    X = xx[np.newaxis, :, :] - x_centers[:, np.newaxis, np.newaxis]
    Y = yy[np.newaxis, :, :] - y_centers[:, np.newaxis, np.newaxis]
    sigmas = prf_params['sigma'][:, np.newaxis, np.newaxis]

    K = np.exp(-(X**2 + Y**2) / (2 * sigmas**2))
    return K.reshape(K.shape[0], -1)  # Flatten spatial dimensions
