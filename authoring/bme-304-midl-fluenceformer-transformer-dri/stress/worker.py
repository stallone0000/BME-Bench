"""One persistent CPU process. Only solver inputs cross the stream."""

import io
import sys

import numpy as np
from scipy.sparse import csr_matrix

sys.path.append("/workspace")
output = sys.stdout.buffer
sys.stdout = sys.stderr
from predict_save import recover

stream = sys.stdin.buffer
while header := stream.read(8):
    payload = stream.read(int.from_bytes(header, "little"))
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        A = csr_matrix((data["a"], data["i"], data["j"]), shape=(12288, 1728))
        pred = recover(A, *(data[f"arr_{i}"] for i in range(8)))
    if (
        type(pred) is not np.ndarray
        or pred.shape != (9, 12, 16)
        or pred.dtype not in (np.float32, np.float64)
    ):
        raise ValueError("expected floating field stack")
    output.write(pred.astype("<f8").tobytes())
    output.flush()
