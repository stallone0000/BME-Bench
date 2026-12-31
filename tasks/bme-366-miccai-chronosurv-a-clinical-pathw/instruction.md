Repair a frozen oncology survival system after a registry migration. Multiple versions of the same feature extractors were in service during the transition. Version labels were lost, the available records differ by patient, and the local follow-up ends early for many patients.

Work in `/workspace`. Implement both site extensions of `Pathway` in `pathway.py`. Recover comparable features for each available stream, then calibrate the graph’s ten conditional event scores using the local censored records. Preserve patient order and the directed clinical pathway. The grader evaluates the restored intermediate states as well as five years of survival and risk ordering.

Read `CONTRACT.md` for the exact interfaces, permitted edits, and acceptance limits. Run `python3 smoke.py` for a small interface check. Your implementation must work offline on CPU without external data. All records and model parameters are synthetic and intended for benchmarking only.
