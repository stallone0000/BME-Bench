# Round 2 private Docker controls

Run bash build.sh in the parent directory. Each invocation of bash validation.sh MODE starts from a clean image, uses the same verifier and saves a JSON result and log in results/r2. The sole exceptions to the standard suite are the explicitly labelled archive replay and fresh validation.

| Mode | Implementation |
| --- | --- |
| archive | Round 1 starter files and verifier, with r1_winner installed. |
| r1_winner | Exact engine edits recovered from ten logged commands. install.sh omits the intermediate diagnostics and smoke invocations. Command 26 wrote its change before a failed smoke test, and command 32 corrected the typing issue. verify-replay.py checks the edit sources, all 120 archived endpoints, installation identities and hardened failures. |
| strong_competent_baseline | Six starts with joint tree optimization, active column selection, nonnegative refits, nonlinear bounded refinement with the full thermal transmission derivative, cumulative supply penalties, exact node-balanced integer allocation, four discrete gate/range repair sweeps per start and exact nonlinear ranking. |
| decoupled_or_static | Independent discrete robust dose fits for each observation, each targeting a third of the prescription. |
| standalone_bypass | Full nonlinear planner with the Gaussian computed independently using the original tables. |
| nop | Unchanged workspace. |
| dev1, dev2 | The reference installation against the packaged suite. |
| fresh1, fresh2 | The reference installation with a private seed offset in a temporary copy of the generator. |
| regression, regression2, regression3 | Re-evaluation of the three earlier held-out sets after improving reserve handling. |

Older controls remain for historical comparison. Only the five negative modes named above count for Round 2.
