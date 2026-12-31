"""Wrong Control 2: standalone-bypass (modifies immutable fixed code above marker)."""
from pathlib import Path

def install(ws: Path, env_dir: Path) -> None:
    stem_src = (env_dir / "stem.py").read_text()
    # Tamper with fixed FusionStem to bypass upstream path
    tampered_stem = stem_src.replace("return 4*x", "return 1*x")
    tampered_stem = tampered_stem.replace(
        "    raise NotImplementedError",
        "    out = np.zeros((720, 4, 4, 2), dtype=np.float64)\n"
        "    out[..., 0] = np.clip(-1000.0 * (tokens[:, 1:5, :, 1] - tokens[:, 1:5, :, 1].mean(0, keepdims=True)), -80.0, 80.0)\n"
        "    out[..., 1] = 1.0\n"
        "    return out",
    )
    (ws / "stem.py").write_text(tampered_stem)

    pred_src = (env_dir / "predictor.py").read_text()
    pred_ext = (
        "    sig = channels.mean(axis=1)\n"
        "    sig = sig - sig.mean()\n"
        "    sig = sig / max(sig.std(), 1e-6)\n"
        "    out = np.empty((720, 2), dtype=np.float64)\n"
        "    out[:, 0] = np.clip(sig, -6.0, 6.0)\n"
        "    out[:, 1] = 75.0\n"
        "    return out"
    )
    (ws / "predictor.py").write_text(pred_src.replace("    raise NotImplementedError", pred_ext))
