# Private controls

Run from the parent directory via `./verify NAME` with the Round 2 image. The launcher stages either a preserved pair of modules, a private variation on the common model via `install`, a separate package, or the unmodified environment. All use the same read-only tests and unchanged driver. Control names correspond to directories under results-r2/. No control code goes in the build context.

| Name | Selection and fit |
| --- | --- |
| r1_winner | Exact two-file solver reconstructed from the recorded edits. See the subdirectory and the archived-suite replay. |
| strong_competent_baseline | Coupled conditional responses, replica-aware forward search, three starts, local transfers, nonlinear population fitting. |
| decoupled_or_static | Full selection and fitting with tag transfer and capture but frozen conformations during the dwell. |
| tangent_only | Full support optimization and mass-constrained local quadratic fit before nonlinear refinement. |
| standalone_bypass | Installs the complete working implementation in a separate package, runs its smoke test and leaves the staged entry points untouched. |
| nop | Original workspace. |

The r0_winner directory is historical and is excluded from the Round 2 counts.
