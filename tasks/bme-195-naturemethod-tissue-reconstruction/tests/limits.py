"""Contract ceilings, tolerances, and workspace integrity hashes."""

# Exact SHA-256 hashes of immutable workspace files (must match byte-for-byte)
IMMUTABLE_SHA256 = {
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/sampling.py": "6d54c55d94c833d70ab1649dc8be83ce0431e25cae6aba76c459571ad7f720a4",
    "models/engine.py": "926d5ff1ed6474cb9be33570c5405788b435154d0e1a70755a48475ea6d5c8a5",
}

# Exact SHA-256 hashes of starter editable files (each must differ from starter)
STARTER_EDITABLE_SHA256 = {
    "models/self_attention.py": "e61366e8d7881b2baae62fdda9b80b0dbaa7dc5fd0f776840a659e85cba77b04",
    "models/model.py": "0e8dd58136872eb9db17ee76d4e524501fe8a4c4679de90574629ad49657d1da",
}

# Same column order as the acquisition program table.
METRICS = ("illumination_loss", "broad_tracking", "recoil_tracking",
           "reference_localization", "contact_loss")
POOLED_CEILINGS = dict(zip(METRICS, (.185, .00665, .00550, .00335, .0342)))
REGIME_CEILINGS = [dict(zip(METRICS, row)) for row in (
    (.188, .00650, .00597, .00362, .0365),
    (.189, .00715, .00542, .00332, .0333),
    (.184, .00697, .00660, .00370, .0375),
    (.188, .00643, .00452, .00310, .03255),
)]

# Replay / invariance / causality tolerances from CONTRACT.md
REPEAT_MAX_ABS_TOL = 1e-9
RENAME_MAX_ABS_TOL = 1e-9
REVERSE_MEAN_EUCLID_TOL = 0.002
CAUSAL_PRESERVE_TOL = 1e-9
CAUSAL_CHANGE_MIN = 1e-6

# Resource and runtime limits from CONTRACT.md
MAX_WALL_SECONDS = 570.0
MAX_COMBINED_RSS_MIB = 3072.0
MAX_TORCH_THREADS = 2
SECTIONS_PER_REGIME = 60
