# Recovered Round 1 submission

The completed command log in trial bme-198-miccai-2-tokenizer-diffe__ZhK2reo has SHA-256 cedb361317f08c784917b4f0d6b79dbf56ce4875e2274ea8899a857362f4943d. recover.py reconstructs the three solver files from the archived starter and the fifteen logged editing commands in dependency order. It excludes profiling and scratch scripts. SHA256SUMS pins the exact installed copies. The reader and scorer come from the benchmark being evaluated. No changes to calling convention or solver code are required.

Run from the authoring directory with the Round 2 image built. Use ./run.sh archive bash -ec '/controls/install.sh r1_winner && /tests/test.sh' to test the frozen Round 1 reader and tests with the same submission. For a paired replay on a busy host, run ./paired2.sh archive-blas r1_winner. This limits BLAS to one worker under the two-CPU quota and uses the same verifier entry point for both submissions.
