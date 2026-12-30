# Round 1 controls

Run from the authoring directory with `bash run-r1.sh build` followed by `bash verify-r1.sh r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop`. Each name gets a fresh container. See logs/r1 under the same name. The unchanged starter is the null submission. The other controls install actual estimators. For three ablations the installer reuses the current exact engine from the read-only solution mount, making their audits as accurate as the reference.

## Archived winner

The Harbor trial name ends in crv5S2t. The shell bodies retained in r0_winner/replay.sh are the code-producing commands of its agent/trajectory.json at zero-based step positions 8, 9, 14, 22 and 26. JavaScript template-string escapes were decoded. Superseded compilations and smoke runs were omitted. Run that script only in a scratch copy of the archived environment. The committed core/models files are the resulting three sources. The control installer copies them without changes and uses the final compiler command. Both rounds have the same protected prefix and call signatures.

`bash replay-r0.sh` uses the archived tests and compares the new result with the saved Harbor verifier record, including all 48 group errors, four pooled errors and both probability maxima. The Round 1 worker passes the same endpoint fields as before plus history and measurement arrays. No adapter approximates, replaces or obstructs the winner.

## Round 1 controls

* The strong baseline constructs a full five-loss ensemble over 1,024 stratified exact draws and performs one full best-replacement sweep. This is a single-start greedy compression baseline. It uses the same weights as the oracle and all eligibility constraints.
* The static objective baseline uses joint inference and full optimization for endpoint structure, graph and radial contact. It does not optimize type KL or type-resolved first-hit risk.
* The standalone implementation computes the full solution and its own contact tensor, substituting a direct entry point for the required reconstruction method. Its scores test the discrimination of the integration checks.
