"""Control 6 (Single-mechanism ablation): Full joint solver WITHOUT distal coupling matrix M estimation."""
from pathlib import Path

def install(target="/workspace/action_utils.py", oracle_path="/sol/tracker.py"):
    p = Path(target)
    marker = "# === TRACKING EXTENSION ===\n"
    head = p.read_text(encoding="utf-8").split(marker, 1)[0] + marker
    ext = Path(oracle_path).read_text(encoding="utf-8")
    # Force M = 0 (zero coupling) while keeping queue-delay recovery, shared-row jumps, separate lags
    old = "    m = np.linalg.solve(V-B.T@u[:,1:],h-B.T@u[:,0])\n    delta = u[:,0]-u[:,1:]@m"
    assert old in ext
    new = "    m = np.zeros(9)\n    delta = u[:,0]"
    ext = ext.replace(old, new)
    p.write_text(head + ext, encoding="utf-8")

if __name__ == "__main__":
    install()
