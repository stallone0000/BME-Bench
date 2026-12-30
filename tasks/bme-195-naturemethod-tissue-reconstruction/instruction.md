# Track tissue through two destructive proximity captures

Only some nuclei retained spatial tags. Reconstruct the others from a mixed molecular panel and two successive spatial assays. Your first map steers the initial exposure. The tissue moves, and your next committed map steers a second exposure with less label available. Track both displaced configurations and recover the original neighborhood map in the scanner frame.

Complete the encoder and coordinate denoiser in `/workspace/models/self_attention.py` and `/workspace/models/model.py`. The existing sampler owns the eight steps. Only observations released by the current step are available. Read `/workspace/CONTRACT.md` for the interface, measurement laws, physical constraints and score.

Work offline on CPU. Run `cd /workspace && python3 smoke.py` for a minimal interface check.
