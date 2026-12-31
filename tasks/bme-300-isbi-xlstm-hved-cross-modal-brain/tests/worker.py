import sys
import io
import numpy as np
import torch
sys.path.insert(0, '/workspace')
from engine import infer

torch.set_num_threads(2)
torch.manual_seed(19)
np.random.seed(19)
torch.use_deterministic_algorithms(True)
source, sink = sys.stdin.buffer, sys.stdout.buffer
sys.stdout = sys.stderr
while True:
    header = source.read(4)
    if not header:
        break
    with np.load(io.BytesIO(source.read(int.from_bytes(header, 'little'))), allow_pickle=False) as z:
        inputs = {k: torch.from_numpy(z[k]) if k != 'psf' else float(z[k]) for k in z.files}
    lab, image = infer(**inputs)
    sink.write(lab.numpy().astype('<i8').tobytes())
    sink.write(image.numpy().astype('<f4').tobytes())
    sink.flush()
