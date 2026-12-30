# Round 1 controls

Use the parent directory’s validation.sh with the mode below. Each mode starts with a clean image and the same verifier. Results live under results/r1.

| Mode | Input to the driver |
| --- | --- |
| r0_winner | The two logged commands and both subsequent patch calls, applied to the original three stubs. replay-archive.sh and verify-replay.py establish the positive and negative replays. |
| strong_competent_baseline | Joint finite-scenario design, eight random starts with a fixed seed, NNLS, nonlinear refit and discrete cyclic repair. |
| decoupled_or_static | A separate robust fit to one third of the prescription at each observation, with quantized pulses. |
| standalone_bypass | The oracle with a mathematically equivalent independent Gaussian implementation. Its output is compared against an intervention on the required kernel. |
| nop | Untouched factory workspace. |

The round0 subdirectory retains the historical controls. They are excluded from Round 1 counts.
