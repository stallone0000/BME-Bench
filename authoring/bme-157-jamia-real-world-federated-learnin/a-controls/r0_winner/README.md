# Winning replay

The third attempt in the archived gate completed with reward 1.0. Its trial suffix is `iD92ZVm`. The SHA-256 of the recorded trajectory is `ba924a5698123674a60273275e01eb3a267bdfeec3a33c7493356072601660f9`.

`recover.py` reads only the recorded source-edit calls, decodes the JavaScript command strings and replays those blocks on a temporary copy of the archived starter. The fingerprint staging file is kept inside that temporary directory. Smoke invocations, scratch experiments and read-only commands are excluded. `edits.sh` records those edits by step number. Run recovery from this directory on the authoring machine. The self-contained `apply.sh` emitted by recovery installs exactly the eight resulting Python modules. The additional streaming entrypoint retains the starter's breath-hold prediction because the winning implementation has no such module.

`verify_evidence.py` checks the trajectory and installer hashes and compares every archived case against the actual winning verifier JSON after removing timing and memory measurements. The replay must pass all 28 old checks. On the upgraded verifier every deployment must reach physical scoring with working encryption and a linked final checkpoint. The audit rejects a failed replay due to a missing module or verifier crash.
