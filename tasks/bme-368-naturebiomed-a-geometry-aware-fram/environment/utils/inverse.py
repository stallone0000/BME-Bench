import numpy as np

def make_sigma(evals, mode='inv_log', alpha=1.0):
    """Build a diagonal regularizer from eigenvalues via different transforms.

    :param evals: Positive eigenvalues defining the base scaling of each mode.
    :param mode: Transform label; one of ``inv_log``, ``log``, ``power``,
        ``power_2``, ``exp``, or ``exp_pos``.
    :param alpha: Exponent to use when ``mode`` equals ``power``.
    :return: Diagonal matrix containing the transformed eigenvalues.
    :raises ValueError: If ``mode`` does not match a supported transform.
    """
    if mode == 'inv_log':
        lam = -1 / np.log(evals)
    elif mode == 'log':
        lam = -np.log(evals)
    elif mode == 'power':
        lam = evals ** (alpha)
    elif mode == 'power_2':
        lam = evals ** (2)
    elif mode == 'exp':
        lam = np.exp(-evals)
    elif mode == 'exp_pos':
        lam = np.exp(evals)  # gamma > 0
    else:
        raise ValueError('unknown mode')
    return np.diag(lam)


def process_evoked_sim(evoked, whitener, factor, evals_lh, evals_rh, emodes_lh, emodes_rh, src, leadfield, mode='inv_log'):
    """Map simulated evoked data into bilateral mode space and recover sources.

    :param evoked: Cleaned evoked response to be projected.
    :param whitener: Whitening operator computed from noise covariance.
    :param factor: Adaptive covariance root in standardized coordinates.
    :param evals_lh: Eigenvalues for left-hemisphere cortical modes.
    :param evals_rh: Eigenvalues for right-hemisphere cortical modes.
    :param emodes_lh: Eigenmodes for the left hemisphere (n_vertices × n_modes).
    :param emodes_rh: Eigenmodes for the right hemisphere (n_vertices × n_modes).
    :param src: Source space descriptor containing vertex indices.
    :param leadfield: Forward model matrix used for the simulation.
    :return: Tuple ``(sources, theta)`` of reconstructed data and mode weights.
    """
    N = evals_lh.shape[0]
    evals = np.concatenate((evals_lh, evals_rh))
    evals[0], evals[N] = evals[1], evals[N + 1]

    lam_matrix = make_sigma(evals, mode=mode)

    # Apply the whitener to decorrelate sensor channels before inversion.
    evoked_whitened = np.sqrt(evoked.nave) * np.dot(whitener, evoked.data)
    evoked_data_std = max(np.std(evoked_whitened), 1e-15)
    evoked_normalized = evoked_whitened / evoked_data_std

    # Whiten the leadfield to keep it consistent with the whitened data vector.
    leadfield_whitened = np.dot(whitener, leadfield)

    G_lh = leadfield_whitened[:, :len(src[0]['vertno'])] @ emodes_lh
    G_rh = leadfield_whitened[:, len(src[0]['vertno']):] @ emodes_rh
    G = np.hstack((G_lh, G_rh))

    # Solve the ridge-regularised system in the Laplacian eigenbasis to obtain mode weights.
    root = factor / np.sqrt(np.diag(lam_matrix))[:, None]
    H = G @ root
    theta = root @ np.linalg.solve(H.T @ H + np.eye(H.shape[1]), H.T @ evoked_normalized)

    half_size = theta.shape[0] // 2
    theta_lh = theta[:half_size, :]
    theta_rh = theta[half_size:, :]

    result_lh = emodes_lh @ theta_lh
    result_rh = emodes_rh @ theta_rh

    result_lh *= evoked_data_std
    result_rh *= evoked_data_std

    ex_data = np.vstack((result_lh, result_rh))

    return ex_data, theta
