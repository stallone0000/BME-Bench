Extend the bidirectional sequence model in `/workspace/model.py` for quality control of synthetic sequencing runs. The instrument reports four fluorescence channels per cycle. The underlying sequence can switch between related templates, lose or gain a cycle of phase, and pass through persistent dye contamination. You have an independent labelled calibration batch from the same run.

Implement `Fusion.encode` to supply the two directional streams used by the existing attention and repositioning layers. Every cycle is scored with its own fluorescence withheld, including the two ends. The system must assign useful probabilities both to the latent instrument and template states and to the implied nucleotide. Keep the fixed part of the module intact.

Read `/workspace/CONTRACT.md` before editing. Run `python3 smoke.py` from `/workspace` for an interface check. Work offline on CPU. Submit your changes in place. The verifier loads only `model.py`.
