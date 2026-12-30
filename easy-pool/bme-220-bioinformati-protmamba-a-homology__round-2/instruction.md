# Switching replay of long protein contexts

A laboratory stores a single low-bit activation archive for each family of unaligned protein sequences. Two readers replay it at fixed precisions. A live reader switches precision at storage and chain boundaries and requests full precision before relocated residues. Its retained state drives a second recurrent block. Pairs of channels share a bandwidth-limited refinement port. Staggered cache queries measure both fixed-reader context and changes in live context across time.

Complete the sequence packer and activation compressor under `/workspace/core`. The verifier reconstructs all three trajectories from your bytes on synthetic inputs.

Read `/workspace/CONTRACT.md` for interfaces, storage, numerical requirements and resource limits. Work offline on CPU. You may add native code and helpers. Leave the implementation ready to import. Run `python3 smoke.py` from `/workspace` for a small interface check.
