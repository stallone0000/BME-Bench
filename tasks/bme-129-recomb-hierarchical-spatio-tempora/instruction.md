# Recover fast functional connectivity from an fMRI feature archive

The archive keeps component summaries and two incomplete sets of activations from a frozen encoder. Its long analysis windows obscure fast changes. Spatial leakage and a brief burst of head motion also alter the measured connections. The archive lost the local polarity conventions for pairs of component maps, so a link can appear to reverse sign between windows.

Extend the existing modules in `/workspace` to recover physically realizable packet correlations and motion power. Support both the archive windows and a shorter analysis window. Accuracy matters for individual links, their dynamics, network-level contrasts and missing activations in a consistent orientation.

Read `/workspace/CONTRACT.md` for the full protocol. Work offline on CPU. The verifier imports your modules directly. Run `python3 smoke.py` for an interface check.
