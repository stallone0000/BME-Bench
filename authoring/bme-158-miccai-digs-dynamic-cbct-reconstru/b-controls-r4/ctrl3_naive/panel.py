import os, tempfile
import numpy as np

class PanelStream:
    def __init__(self, mix):
        self.mix = np.asarray(mix, dtype=np.float32)
        phi = np.arange(8) * np.pi / 8
        self.axes = np.stack((np.cos(phi), np.sin(phi)), axis=1)

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        # Naive least squares (no outlier rejection), naive mean monitor, no lag/dose/sharing/scatter!
        shift = (self.axes.T @ np.asarray(gauge, dtype=np.float64) / 4.0).clip(-16.0, 16.0).astype(np.float32)
        g = max(float(np.mean(monitor)), 0.1)
        read = np.exp(-np.asarray(projections, dtype=np.float64)) / g
        mono = np.maximum(-np.log(np.clip(read, 1e-4, 1.0)), 0.0)
        mono[np.asarray(invalid, dtype=bool)] = 0.0
        return mono.astype(np.float32), shift

def calibrated_scene(input_npz, output_dir):
    from cbct4d.dataset import Scene
    with np.load(input_npz, allow_pickle=False) as f:
        scan = dict(f)
    st = PanelStream(scan["mix"])
    out = [st.step(*args) for args in zip(*(scan[k] for k in ("projections","invalid","gauge","monitor","soft","scatter","retain")))]
    lines, offs = np.stack([x[0] for x in out]), np.stack([x[1] for x in out])
    np.savez(os.path.join(output_dir, "panel.npz"), mono=lines, shift=offs)
    scan["offDetector"] = scan["offDetector"] + offs.T
    scan["projections"] = lines
    with tempfile.NamedTemporaryFile(suffix=".npz") as tmp:
        np.savez(tmp, **scan); tmp.flush()
        return Scene(tmp.name, data_device="cuda", shuffle=False)
