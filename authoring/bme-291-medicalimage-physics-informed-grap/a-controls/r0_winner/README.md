# Archived winner replay

The archived agent command log has SHA-256 7af737e9fa710f2ccefe49128362989754e54549efb2d6a30ae333dc161b3342. The source trial is the single attempt recorded in ../../HARBOR-SOL62M-R0.json. replay.sh contains its file-writing heredocs in order from items 7, 13, 16, 19 and 22. Item 13 includes the first adaptive prior change following the temporary fixture creation. Run that replay in a scratch copy of the Round 0 environment. The resulting files are stored here in full. install.sh copies them unchanged and runs the public smoke.

The old-verifier results are in ../../runs-r1/original. The new-verifier results are in ../../runs-r1/r0_winner. Both use exactly the same solver. The original and current immutable source prefixes match byte for byte.
