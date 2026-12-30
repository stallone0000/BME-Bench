# Multimodal lesion triage with delayed review

A skin lesion service uses five classifiers that combine clinical charts and optical-density images. The same team handles new scans, quality checks, disagreement reviews and follow-up consultations. Today's acquisition decisions and diagnosis sets reserve staff time up to five days ahead. Biopsy results arrive late, and the reliability of charts and cameras can change within a shift.

The service also audits individual lesions. Its console must commit to a small set of paired captures before the initial risk screen and the subsequent assessment of image and chart evidence. The saved captures must still represent the lesion after either outcome at each stage.

Complete `/workspace/src/ensemble.py` and `/workspace/src/interpretability_vision.py`. Implement calibration, chart-first attribution, sparse review and a causal clinic session. Preserve the entry points used by the frozen PyTorch pipeline. The full specification, scoring rules, permissions and resource limits are in `/workspace/CONTRACT.md`.

Work offline on CPU. Run `python3 smoke.py` in `/workspace` for a minimal interface check. All examinations and operational rules are synthetic and for model validation only.
