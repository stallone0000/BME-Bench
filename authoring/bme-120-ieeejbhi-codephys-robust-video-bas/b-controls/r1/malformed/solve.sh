sed -i 's/return traces, np.zeros(reference.shape)/return traces, np.full(reference.shape,np.nan)/' /workspace/spatial.py
