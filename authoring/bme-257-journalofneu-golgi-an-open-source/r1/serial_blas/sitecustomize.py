"""For the additional throughput check only. Same BLAS limit as the oracle."""
import numpy
import scipy.linalg
from threadpoolctl import threadpool_limits
limit = threadpool_limits(limits=1, user_api="blas")
