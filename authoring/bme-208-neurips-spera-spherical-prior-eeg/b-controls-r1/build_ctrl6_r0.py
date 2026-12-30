"""Build and verify Control 6: archived Round 0 winning strategy ported to Round 1 API."""
from pathlib import Path
import sys

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/authoring/bme-208-neurips-spera-spherical-prior-eeg/b-controls-r1")
from build_controls import build_variant, GOOD_LEAD_FIELD, CTRL_ROOT

ROUND0_ENCODER_EXT = '''    def recover(self, record, field):
        """Archived Round 0 winning strategy: carries neural+ocular state across gates,
        uses static G=F(xyz), exact per-gate Woodbury (e,d) likelihoods, 32 posterior draws,
        without electrode memory H, cable drive w, moving cap F(cap), or (h,k) Markov coupling."""
        from ._blind_filter import run_gate
        rec_r0 = dict(record)
        # Round 0 had no cable drive (drive=0), static cap (cap=xyz), no electrode memory H, no (h,k) Markov
        import numpy as np
        rec_r0["drive"] = np.zeros_like(record["drive"])
        rec_r0["cap"] = record["xyz"]
        return run_gate(self, rec_r0, field, mode="no_memory", S=32)
'''

build_variant("ctrl6_round0_strategy", GOOD_LEAD_FIELD, ROUND0_ENCODER_EXT)
# Also disable Markov coupling in ctrl6's copy of _blind_filter.py
p = CTRL_ROOT / "ctrl6_round0_strategy/eeg/_blind_filter.py"
txt = p.read_text(encoding="utf-8")
txt = txt.replace('use_markov = mode not in ("map_mean", "no_markov", "myopic")', 'use_markov = False')
p.write_text(txt, encoding="utf-8")
print("Built ctrl6_round0_strategy")
