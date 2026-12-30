# Federated lung CT segmentation and causal respiratory tracking

Repair the hospital federation under `/workspace/fedrad/` and extend the deployed segmenter to follow lung disease during sparse respiratory CT acquisition. Read `/workspace/CONTRACT.md` in full. It defines the interfaces, physical coordinates, safety rules and scoring.

Keep the Kaapana and nnU-Net workflow operational through label harmonization, privacy-preserving fingerprinting, encrypted rounds, interrupted jobs, checkpoint export, local specialization and physical evaluation. Produce native 3D NIfTI masks for all three deployment scenarios. The exported model must reproduce the zero-shot masks.

Implement `fedrad.runtime.respiratory.track_phase`. A site receives its frozen reference prediction, the reference CT and one acquisition at a time. Each returned deformation immediately determines the reconstructed CT and the contribution to cumulative pathology occupancy. The only mutable history that survives between calls is the returned restart state.

Edit only the modules allowed by the contract. Keep `fedrad/runtime/local_backend.py` unchanged. Run the minimal interface check with

```bash
python3 /workspace/smoke/run_smoke.py
```
