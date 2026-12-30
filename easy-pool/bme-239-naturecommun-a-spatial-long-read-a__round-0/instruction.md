# Recover spatial molecules from mapped long reads

A spatial sequencing run has produced multiple noisy copies of individual RNA molecules. The capture spots have short, split identifiers. A wrong spot moves expression between tissue locations, while a split or merged family distorts molecule counts and which splice evidence is retained.

Complete the two extension points in `/workspace/caller.py` and `/workspace/umi_filtering.py`. Recover spot and molecular identifiers and assign reads to original molecules within each gene. The installed pipeline supplies mapped reads and chooses one representative per reported family. Both your per-read output and your family assignments matter.

Read `/workspace/CONTRACT.md` for the interfaces, observation model and five loss limits. Run `python3 smoke.py` in `/workspace` for an interface check. Leave the solution there, ready for offline CPU inference. The verifier supplies the fixed pipeline and imports your modules. There is no command-line prediction file to submit.
