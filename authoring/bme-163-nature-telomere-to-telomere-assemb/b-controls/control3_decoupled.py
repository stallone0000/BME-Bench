#!/usr/bin/env python3
"""Control 3: Decoupled / naive — fixes Stage 1 Rust engine cleanly, but leaves
Stage 2 and Stage 3 as decoupled single-site strand-collapsed majority consensus
(ignores haplotype phasing, strand bias, and homopolymer asymmetry).
MUST FAIL 0.0 on quantitative locks while passing F1/F2 system integrity!
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_stage1_fix import apply_stage1_fixes

apply_stage1_fixes()
print("Applied Control 3: decoupled-naive")
