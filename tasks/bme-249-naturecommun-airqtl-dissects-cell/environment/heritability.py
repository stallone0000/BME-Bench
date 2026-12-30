def prod(p1, dar, dbr, mdiag):
	"""Product of two matrices A,B using pre-computed values.
	But not containing sigma (variance) multiplier.
	p1: 	A^T*B
	dar,
	dbr:	A^T*Q1^T, B^T*Q1^T
	mdiag:	Diagonal matrix to be put in the middle
	"""
	import numpy as np
	ans = p1 - np.matmul(dar, (mdiag * dbr).T)
	return ans

# --- extension ---
def infer(gram, cross, energy, df):
    raise NotImplementedError
