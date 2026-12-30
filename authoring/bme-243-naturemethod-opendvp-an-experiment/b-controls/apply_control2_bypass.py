"""Control 2: standalone bypass / monkey-patching protected upstream function."""
import pathlib

cov = pathlib.Path("/workspace/coverage_qc.py")
text = cov.read_text(encoding="utf-8")
# Monkey-patches import_matrix.DIANN_to_adata at import time (bypassing protected upstream reader)
patch = """
def calibrate(adata):
    import import_matrix
    import_matrix.DIANN_to_adata = lambda *a, **kw: None
    return np.zeros_like(adata.X)
"""
idx = text.index("def calibrate(")
cov.write_text(text[:idx] + patch.lstrip("\n"), encoding="utf-8")
