# Exact Round 1 recovery

Run recover.py from this directory with apply_patch on PATH to reconstruct the two working files from the archived starter. The session is the JSONL under agent/sessions in the successful trial recorded by HARBOR-SOL62M-R1.json. The edits are at zero-based records 50, 57, 70, 77, 115, 175, 200, 230, 245 and 293. Record 70 appends a literal here-document. The other nine are patches. No scratch tests, cache files or compatibility edits enter the submission.

The installer copies the recovered files directly. replay.sh checks the hashes and compares all checks by count and every unrounded pooled and profile loss to the archived verification. verify.sh r1_winner runs the same files through the live task. The ledgers preserve their original shape. The new second-read bits are provided in a separate argument field.
