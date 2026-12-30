def eigen(mk, nc, tol=1E-8):
	"""Computes eigenvalues and eigenvectors for full (per sample) kinship matrix.
	Uses reduced (per donor) representation of kinship matrix as input.
	mk:		numpy.array(shape=(nd,nd)) Kinship matrix between donors
	nc:		numpy.array(shape=(nd,)) Number of cells/samples from each donor.
			Must match every row/column of mk.
	tol:	Tolerance level of small eigenvalues. When any eigenvalue is smaller than tol
			times the largest eigenvalue, it's regarded as 0 and therefore mk is low rank.

	Return:	(mkl,mku). Full kinship matrix mk_{full}=mku_{full}^T*mkl*mku_{full}
	mkl:	numpy.array(shape=(nk,)) Eigenvalues
	mku:	numpy.array(shape=(nk,nd)) Reduced eigenvectors
			Each full eigenvector x is:
			mku_{full}[x]=np.concatenate([np.repeat(y,(dd==y).sum()) for y in mku[x]])

	Dimensions: 
	nd:		Number of Donors
	"""
	import logging

	import numpy as np
	from scipy.linalg import svd
	if mk.ndim != 2:
		raise ValueError('kinship matrix must have 2 dimensions.')
	nd = mk.shape[0]
	if mk.shape[1] != nd:
		raise ValueError('kinship matrix must be a square matrix.')
	if nc.shape != (nd, ):
		raise ValueError(
			'ncell should have shape ({},) instead of {}. Check sizes of kinship matrix and ncell.'
			.format(nd, nc.shape))
	if (nc < 0).any():
		raise ValueError('ncell must be all positive integers.')
	if tol < 0 or tol >= 1:
		raise ValueError('tol must be between 0 and 1')

	t1 = svd((mk.T * np.sqrt(nc)).T * np.sqrt(nc))
	mkl = t1[1]
	mku = t1[2] / np.sqrt(nc)
	t2 = mkl.min()
	if t2 < 0:
		raise ValueError('Kinship matrix is not semi-positive definite.')
	t3 = tol * mkl.max()
	if t2 <= t3:
		t2 = mkl > t3
		logging.warning(
			'Kinship matrix is low rank. Removed {}/{} eigenvectors.'.format(
				mkl.size - t2.sum(), mkl.size))
		mkl = mkl[t2]
		mku = mku[t2]

	return (mkl, mku)


# --- extension ---
def prepare(y, dosage, counts, quality):
    raise NotImplementedError
