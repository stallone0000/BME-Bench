"""Control 5 (Single-mechanism ablation): Full joint solver WITHOUT unmarked camera queue-delay recovery."""
from pathlib import Path

def install(target="/workspace/action_utils.py", oracle_path="/sol/tracker.py"):
    p = Path(target)
    marker = "# === TRACKING EXTENSION ===\n"
    head = p.read_text(encoding="utf-8").split(marker, 1)[0] + marker
    ext = Path(oracle_path).read_text(encoding="utf-8")
    # Disable only the camera queue-delay burst reassociation block
    assert "if it >= 3:" in ext
    ext = ext.replace("if it >= 3:", "if False:  # queue delay disabled")
    p.write_text(head + ext, encoding="utf-8")

if __name__ == "__main__":
    install()
