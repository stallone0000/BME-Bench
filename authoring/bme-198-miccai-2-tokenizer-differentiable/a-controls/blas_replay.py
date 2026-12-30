"""Diagnostic replay under one BLAS worker within the same two-CPU quota."""
import numpy, scipy.linalg, torch, runpy
from threadpoolctl import threadpool_limits
with threadpool_limits(1, user_api='blas'):
    runpy.run_path('/tests/run_verifier.py',run_name='__main__')
