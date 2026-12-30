# Recover a shared regulatory network

A molecular profiling study measured upstream assays and downstream transcript abundances together in several independent cohorts. The lab needs a directed, signed transcript network that accounts for regulatory cascades. A spurious link can imply many false downstream relationships. A missed intermediate can disconnect an entire pathway.

Complete the two inference stages in `/workspace/order.R` and `/workspace/effects.R`. The existing R engine updates its candidate regulators using your first result. Its resulting eligibility mask constrains the second. Submit working code in place, including any local helpers it needs. Only the integrated engine is evaluated.

Read `/workspace/CONTRACT.md` for the measurement model, interface and acceptance limits. Run `Rscript --vanilla smoke.R` from `/workspace` to check interface compatibility. The smoke case has no accuracy target. The full evaluation is offline and CPU only.
