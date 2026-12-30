# Recover instantaneous and delayed regulation

The lab has paired molecular assays from several conditions. A change in transcript abundance can reflect an immediate cascade, persistence of the previous state or delayed feedback. The lab needs signed networks that distinguish these routes and reproduce how deviations propagate through changing conditions.

Complete the two inference stages in `/workspace/order.R` and `/workspace/effects.R`. Your ordering changes the engine's refreshed regulator pools and irreversibly constrains the instantaneous edges available to the second stage. Only the integrated engine is evaluated.

Read `/workspace/CONTRACT.md` for the measurement model, interfaces, resource limits and scoring. Run `Rscript --vanilla smoke.R` from `/workspace` for a single interface check. Evaluation runs offline on CPU.
