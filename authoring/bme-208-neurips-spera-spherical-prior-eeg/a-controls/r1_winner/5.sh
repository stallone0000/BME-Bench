sed -i 's/(memory_weights @ record\["drive"\].transpose(0, 2, 1)\[\.\.\., None\])\[\.\.\., 0, 0\]/np.einsum("t,ctw->cw", memory_weights, record["drive"])/' eeg/recovery.py
sed -i 's/wave \*= 15 \/ np.maximum(15, np.max(np.abs(wave), axis=1, keepdims=True))/peak = 15 - 1e-12\n        wave *= peak \/ np.maximum(peak, np.max(np.abs(wave), axis=1, keepdims=True))/' eeg/recovery.py
