# Track the distal echo during aspiration

A navigation display follows a reciprocating biopsy needle in a rectified in-plane ultrasound strip. It needs a current tip marker and a second marker for the display latency two frames ahead. Near reversals the tip can vanish, tissue can move with the probe, and a secondary reflector may look more convincing than the needle. An occasional large jump matters even when average localization looks good.

Complete the image evidence head in `/workspace/transhead.py` and the causal tracker in `/workspace/model_builder.py`. The installed scanner supplies both the current spatial response and a dynamic template on every call. Use both. Keep each cine independent, including when several cines arrive together. No model downloads, training data, or saved test predictions are available.

Read `/workspace/CONTRACT.md` for coordinates, timing, permitted changes, and both sets of scoring limits. Run `python3 smoke.py` in `/workspace` to check the interface. The smoke check has no accuracy test. This is an engineering benchmark on phantoms only.
