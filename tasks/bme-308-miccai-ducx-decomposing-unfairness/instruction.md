# Restore a chest imaging audit after a broken study join

Two exports survived a clinical QA migration. The archive has chest projections, demographics and adjudicated answers. The tool service kept degraded previews, responses and tool histories. Study identifiers disappeared between exports. Each batch contains the same studies on both sides, in different orders. Mislinking a single study can reverse a subgroup contrast for an infrequently used tool.

Extend the existing analysis in `/workspace/fairness_posthoc.py`. Implement `link` and `run_single` to recover fractional study links and report disparities in accuracy, accuracy conditional on tool exposure, routing and response language. Each site supplies a linked calibration cohort. The evaluation uses synthetic projections and simulated traces throughout. This is an offline audit, with no patient identification or clinical intervention.

Read `/workspace/CONTRACT.md` for the arrays, statistical definitions and acceptance limits. Keep the supplied trajectory extractor unchanged. You can add Python helpers in the workspace. Run `python3 smoke.py` for a small interface check. The verifier imports the two functions directly. Work offline on CPU with the installed packages.
