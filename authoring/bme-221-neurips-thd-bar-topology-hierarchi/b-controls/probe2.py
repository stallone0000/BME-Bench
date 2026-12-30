"""Test aligned-axis asymmetric radial+antiphase codebook geometry."""
import numpy as np
from model.norm_ms_quantizer import NormMSVectorQuantizer
from solvers import (
    ExactBayesSolver,
    MyopicExactSpatialSolver,
    NoPickupCouplingSolver,
    ExactPJensenASolver,
    FactorizedTemporalMapPickupSolver,
    CoordinateMeanFieldSolver,
)
import calibrate as cal


def make_eeg_book_and_kernels(rng, scale_gains, book_scale=5.8, rot_strength=0.10, quad_ratio=0.25):
    """Structured EEG codebook with dominant radial axis per band + anti-phase states."""
    # Asymmetric magnitudes along primary axis + small quadrature component
    # Gives AMP/WF ~ 0.60 for ExactBayes AND huge Jensen penalty for ||D||!
    base_motifs = np.array([
        [0.05,  0.10],
        [0.90,  0.25],
        [2.35, -0.20],
        [-1.75, 0.35],
        [3.10,  0.15],
    ], dtype=np.float64)
    # Adjust quadrature scale
    base_motifs[:, 1] *= (quad_ratio / 0.25)

    book = np.empty((5, 6), dtype=np.float64)
    for b in range(3):
        theta = rng.uniform(0.0, 2.0 * np.pi)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        perm = rng.permutation(5)
        pts = base_motifs[perm] @ R.T
        pts *= rng.uniform(0.92, 1.08, size=(5, 1))
        book[:, 2 * b : 2 * b + 2] = pts

    rms_norm = np.sqrt(np.mean(np.sum(book * book, axis=1)))
    book = book * (book_scale / rms_norm)

    kernels = np.empty((5, 6, 6), dtype=np.float64)
    for s in range(5):
        # Small band-preserving rotations + mild cross-band coupling
        M_s = np.zeros((6, 6), dtype=np.float64)
        for b in range(3):
            ang = rng.uniform(-0.22, 0.22)
            cb, sb = np.cos(ang), np.sin(ang)
            M_s[2*b:2*b+2, 2*b:2*b+2] = np.array([[cb, -sb], [sb, cb]])
        if rot_strength > 0:
            A = M_s + rot_strength * rng.normal(size=(6, 6))
            Q, Rm = np.linalg.qr(A)
            Q = Q * np.sign(np.diag(Rm))[None, :]
            M_s = Q
        M_s = scale_gains[s] * M_s
        kernels[s] = 2.0 * M_s - np.eye(6)
    return book, kernels


cal.make_book_and_kernels = lambda rng, sg, book_scale=5.8, rot_strength=0.10, band_aniso=0.25: make_eeg_book_and_kernels(
    rng, sg, book_scale=book_scale, rot_strength=rot_strength, quad_ratio=band_aniso
)

decoder = NormMSVectorQuantizer()
cfg = dict(
    T=24,
    book_scale=5.8,
    scale_gains=[1.15, 1.35, 1.28, 0.90, 0.88],
    rot_strength=0.08,
    band_aniso=0.22,
    global_diag=0.82,
    zone_peak=0.924,
    peak_s2=0.73,
    peak_s3=0.69,
    peak_s4=0.65,
    switch_diag=0.72,
    pickup_amp=7.0,
    ch_drop_rate=0.18,
    sigma_lo=2.3,
    sigma_hi=4.0,
    outage_mode="rolling",
    vary_bank=True,
    vary_trans=False,
    hetero_sigma=True,
    shuffle_names=True,
)
rng = np.random.default_rng(202504)
recs = [cal.generate_recording(rng, cfg) for _ in range(5)]

solvers = [
    ("ExactBayes", ExactBayesSolver),
    ("MyopicSpatial", MyopicExactSpatialSolver),
    ("NoPickup", NoPickupCouplingSolver),
    ("ExactP_JensenA", ExactPJensenASolver),
    ("FactTemp_MapU_JensenA", FactorizedTemporalMapPickupSolver),
    ("CoordMeanField", CoordinateMeanFieldSolver),
]
print(f"{'Solver':<24} {'WF':>7} {'LC':>7} {'AMP':>7} {'TB':>7} {'OB':>7} {'maxB':>6}")
print(f"{'POOLED CEILING':<24} {18.15:7.3f} {9.42:7.3f} {10.84:7.3f} {0.460:7.3f} {0.187:7.3f}")
print(f"{'TARGET (20% headroom)':<24} {14.52:7.3f} {7.54:7.3f} {8.67:7.3f} {0.368:7.3f} {0.150:7.3f}")
for name, cls in solvers:
    ms = [cal.score_recording(decoder, f, tr, cls) for f, tr in recs]
    avg = {k: np.mean([m[k] for m in ms]) for k in ms[0]}
    print(
        f"{name:<24} {avg['waveform']:7.3f} {avg['local_contrast']:7.3f} "
        f"{avg['amplitude']:7.3f} {avg['token_brier']:7.3f} {avg['outage_brier']:7.3f} {avg['max_B']:6.1f}"
    )
