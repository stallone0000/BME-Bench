# Archive a long protein context on a small device

A laboratory needs to replay internal activations of a recurrent protein encoder from a compact archive. Each record contains related chains of different lengths. Some stretches are moved to the end of their chain for evaluation. Original coordinates matter even after those moves. A small storage error can persist across many chains and spoil the readout at a moved stretch.

Complete the existing sequence packer and activation compressor under `/workspace/core`. Produce a deterministic, fixed-size archive that preserves the fast and slow state components, the readouts for moved residues and the state handed to the next chain. The verifier decodes your bytes and measures the resulting numerical errors on synthetic families.

Read `/workspace/CONTRACT.md` for the interfaces, format, limits and scoring. Work offline on CPU. You may add native code and helpers. Leave the implementation ready to import. Run `python3 smoke.py` from `/workspace` for a small interface check.
