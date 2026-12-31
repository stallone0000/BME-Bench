# Recover differentiation dynamics from destructive snapshots

A single-cell assay samples replicate microcultures at several visits. Each assay consumes the cells it measures. The same well can be sampled again, but individual cell identities never persist. Plate shifts, abnormal aliquots and a changing mixture of maturation states complicate reconstruction.

Complete the encoder in `/workspace/lib/model.py`. For a new panel, infer a local continuous-time operator at each requested entry maturity. The existing decoder will use those operators to evolve unseen populations and attribute the changes to individual expression channels. Both population predictions and signed contributions must be accurate, including during rapid transitions.

Read `/workspace/CONTRACT.md` for the interface, units, invariants, metrics and acceptance limits. Work offline on CPU with the installed scientific Python stack. Submit the implementation in place. Running `cd /workspace && python3 smoke.py` checks the interface only. The unmodified starter passes that check.
