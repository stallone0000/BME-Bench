"""Fixed one-frame-at-a-time inference path."""
import sys
import numpy as np
import torch
import adapter
import bank


@torch.inference_mode()
def track(frames):
    torch.manual_seed(0)
    layer = adapter.make_filter()
    entries = []
    prev = None
    for t, (phase, image, hint) in enumerate(frames):
        features = adapter.encode(layer, image if t == 0 else prev, image)
        key = torch.from_numpy(features[1].reshape(-1,1,1))
        if t == 0:
            contours, logit = hint.copy(), 10.
        else:
            f, p, ids = bank.select_memory_by_similarity_and_iou(
                entries, key, 1, 'cpu', t, phase, features, hint)
            k = ids.numel()
            f = f.reshape(48,k,2).permute(1,2,0).unsqueeze(-1)
            p = p.reshape(48,k,2).permute(1,2,0).unsqueeze(-1)
            history = [bank.unpack(f[j:j+1], p[j:j+1], entries[i][2])
                       for j,i in enumerate(ids[0])]
            contours, logit = adapter.decode(t, phase, features.copy(), hint.copy(), history)
        contours = np.array(contours, dtype=np.float32, order='C', copy=True)
        logit = float(logit)
        assert contours.shape == (2,48) and np.isfinite(contours).all()
        assert -10 <= logit <= 10
        pos = torch.tensor([t,phase],dtype=torch.float32)[None,:,None,None].expand(1,2,48,1)
        bank.update_memory_bank(entries, torch.from_numpy(contours)[None,:,:,None],
                                pos, torch.tensor([[logit]]), key.reshape(1,-1), 'cpu')
        prev = image
        yield contours


def read_frames():
    while True:
        raw = sys.stdin.buffer.read((1+48*50)*4)
        if not raw:
            return
        x = np.frombuffer(raw, '<f4')
        yield float(x[0]), x[1:-96].reshape(48,48), x[-96:].reshape(2,48)


if __name__ == '__main__':
    torch.set_num_threads(1)
    frames = read_frames()
    n = int(sys.argv[1])
    from itertools import islice
    for _ in range(n):
        for contour in track(islice(frames, 33)):
            sys.stdout.buffer.write(contour.tobytes())
            sys.stdout.buffer.flush()
