# Recovered submission

The trial directory under synth/harbor-jobs is
`bme-sol-bme-161-iclr-se-diff-sim-r1-a1-1798608009/bme-161-iclr-se-diff-simulator-a__wLGWbso`.
The agent recorded its edits in agent/trajectory.json. recover.py reads the
two heredocs at steps 10 and 11 and applies the inspected Python edits at
18, 19, 31, 36, 44, 46 and 47 in order. Only use that trusted transcript.
Run ./prove_recovery.sh from the authoring folder
to recover in a separate directory, check hashes and compare all archived
measurements. The control installer copies the two saved modules unchanged.
