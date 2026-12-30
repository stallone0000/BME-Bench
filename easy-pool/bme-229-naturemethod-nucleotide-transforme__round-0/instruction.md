# Compile a shared DNA attention cache

A laboratory needs to replay a bidirectional DNA encoder over an intact sequence and three masked views. The deployment kernel can read only a common subset of key/value positions. A locally accurate approximation can still systematically shift interval occupancy or the response to masking.

Implement `MultiHeadAttention.plan(panel)` inside the compiler markers in `/workspace/layers.py`. Supply one shared index vector and per-layer, per-head log weights. The evaluator replays the resulting cache through both blocks and the vocabulary head. It checks six fidelity and conservation measures, both overall and in every group.

Read `/workspace/CONTRACT.md` for the interface and score. Run `python3 smoke.py` in `/workspace` for an interface check. Work offline on CPU. This is a numerical compression benchmark with fixed synthetic inputs and parameters. It makes no claim about biological prediction accuracy.
