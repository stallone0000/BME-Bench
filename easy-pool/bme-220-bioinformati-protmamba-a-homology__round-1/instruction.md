# Progressive replay of long protein contexts

A laboratory archives activations from a recurrent encoder of unaligned protein families. A low-bandwidth reader can fetch only the signed four-bit samples. A second reader also receives a small refinement table. Both must preserve context through long runs of related chains. The device can switch precision at checkpoints, and pairs of channels feed a shared recurrent block. The readers also query cached states on staggered clocks. Each query projects a snapshot from sixteen tokens earlier using the current token’s weights. The device combines all twelve projections into one scalar before measuring distortion. Errors can persist into the next chain or distort the readout just before a relocated residue.

Complete the existing sequence packer and activation compressor under `/workspace/core`. Return one fixed-size archive per family for both readers. The verifier reconstructs all states from your bytes on synthetic inputs.

Read `/workspace/CONTRACT.md` for the interfaces, storage format, numerical requirements and limits. Work offline on CPU. You may add native code and helpers. Leave the implementation ready to import. Run `python3 smoke.py` from `/workspace` for a small interface check.
