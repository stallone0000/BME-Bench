Implement iterative review of possible compound heterozygotes in a family sequencing pipeline. A child carries two different variants in one gene. They may disrupt opposite chromosome copies, or both may sit on just one. Noisy molecules, sparse parental reads and an incompletely observed sibling make that distinction uncertain.

Complete the two extension points in `/workspace/run_small_filtering.py` and `/workspace/utils.py`. Preserve the existing annotation, pedigree and pairing code. Deliver evidence updates for human review and calibrated phase and segregation probabilities. An unchanged pair should never consume another review slot.

Read `/workspace/CONTRACT.md` for data semantics, file boundaries, numerical requirements and scoring. Run `python3 smoke.py` for an interface check. The image runs offline on CPU. All inputs are synthetic and outputs are research triage scores.
