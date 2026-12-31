"""Control 2a: Prefix tamper / operator shadow bypass."""
import shutil

def patch_workspace(src_action_utils: str, dst_action_utils: str):
    with open(src_action_utils, "r", encoding="utf-8") as fh:
        txt = fh.read()
    # Keep prefix intact visually, but shadow landmarks/fields below the extension marker
    addition = '''
def landmarks(q):
    return np.zeros(q.shape + (3,), dtype=np.float64)

def reconstruct(pixels, enc, f, baseline, sigma):
    T = pixels.shape[0]
    x = np.array(enc[3:3+T], dtype=np.float64, copy=True)
    x[:, 0] = np.clip(x[:, 0], -40.0, 40.0)
    x[:, 1] = np.clip(x[:, 1], -40.0, 40.0)
    x[:, 2] = np.clip(x[:, 2], 50.0, 125.0)
    n = np.linalg.norm(x[:, 3:6], axis=1, keepdims=True)
    x[:, 3:6] *= np.minimum(1.0, 2.5 / np.maximum(n, 1e-12))
    x[:, 6] = np.clip(x[:, 6], -1.2, 1.2)
    x[:, 7:9] = np.clip(x[:, 7:9], 0.0, 0.8)
    return x
'''
    marker = "# === TRACKING EXTENSION ===\n"
    idx = txt.index(marker) + len(marker)
    with open(dst_action_utils, "w", encoding="utf-8") as fh:
        fh.write(txt[:idx] + addition)

if __name__ == "__main__":
    import sys
    patch_workspace(sys.argv[1], sys.argv[2])
