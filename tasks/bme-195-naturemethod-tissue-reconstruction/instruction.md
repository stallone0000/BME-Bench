# Recover a tissue map through three destructive reads

Only some nuclei retained spatial tags. Reconstruct the rest from a molecular panel and a sequence of proximity and optical measurements. The section slips during the first wash, recoils under a second disturbance, then partially recovers. Each map you commit steers the next exposure and consumes finite label. Track the moving nuclei and restore their original scanner coordinates and local neighborhoods.

Complete the section encoder and coordinate denoiser in `/workspace/models/self_attention.py` and `/workspace/models/model.py`. The existing sampler owns the eight steps. Read `/workspace/CONTRACT.md` for the interface, observation laws, physical constraints and score.

Work offline on CPU. Run `cd /workspace && python3 smoke.py` for a minimal interface check.
