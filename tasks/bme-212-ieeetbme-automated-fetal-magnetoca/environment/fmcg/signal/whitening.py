import numpy as np


def get_whitening_matrix(sig, eps=1e-6, method="PCA"):
    """
    Compute the whitening matrix for a given signal using various methods.

    Whitening is a transformation that decorrelates the input signal and
    scales it to have unit variance. This function supports multiple
    whitening methods, including PCA, ZCA, ZCA-corr, and PCA-corr.

    Parameters:
        sig : ndarray
            Input signal array of shape (n_samples, n_features).
        eps : float, optional
            Small constant added to eigenvalues for numerical stability. Default is 1e-9.
        method : str, optional
            Whitening method to use. Options are:
            - "PCA": Principal Component Analysis whitening.
            - "ZCA": Zero-phase Component Analysis whitening.
            - "ZCA-corr": ZCA whitening with correlation matrix.
            - "PCA-corr": PCA whitening with correlation matrix.
            Default is "PCA".

    Returns:
        W : ndarray
            Whitening matrix of shape (n_features, n_features).

    Notes:
        - PCA whitening transforms the data into a space where the covariance
        matrix is diagonal and scales the components to have unit variance.
        - ZCA whitening produces a transformation that is as close as possible
        to the original data in terms of Euclidean distance.
        - ZCA-corr and PCA-corr use the correlation matrix instead of the
        covariance matrix for whitening, which normalizes the data by its
        standard deviation before applying the transformation.
    """
    R = np.cov(sig.T)
    U, S, _ = np.linalg.svd(R, hermitian=True)


    if method == "PCA":
        W = np.diag(1.0 / np.sqrt(S + eps)) @ U.T
    elif method == "ZCA":
        W = U @ np.diag(1 / np.sqrt(S + eps)) @ U.T
    elif method == "ZCA2":
        W = U @ np.diag(1 / (S + eps)) @ U.T
    elif method == "SSP":
        k = 11
        W = np.eye(U.shape[0]) - (U[:, :k] @ U[:, :k].T)
    elif method == "ZCA-corr":
        V_ = np.diag(1.0 / (np.std(R, axis=0) + eps))
        P = np.corrcoef(R, rowvar=False)
        UP, SP, _ = np.linalg.svd(P, hermitian=True)
        W = UP @ np.diag(1.0 / np.sqrt(SP + eps)) @ UP.T @ V_
    elif method == "PCA-corr":
        V_ = np.diag(1.0 / (np.std(R, axis=0) + eps))
        P = np.corrcoef(R, rowvar=False)
        UP, SP, _ = np.linalg.svd(P, hermitian=True)
        W = np.diag(1.0 / np.sqrt(SP + eps)) @ UP.T @ V_
    else:
        raise ValueError(f"Unknown whitening method: {method}")
    return W


