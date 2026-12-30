# Semantic 4D Endoscopic Surgical Scene Reconstruction & Text-Promptable 3D Querying

You are working inside `/workspace`, which contains a CUDA-accelerated deformable 3D Gaussian Splatting and semantic feature codebase (`scene/`, `gaussian_renderer/`, `autoencoder/`, `utils/`, pre-compiled editable CUDA extensions in `submodules/depth-diff-gaussian-rasterization` and `submodules/simple-knn`, and the starter entrypoint `/workspace/surg_scene_engine.py`).

## Task

Read `/workspace/CONTRACT.md` carefully. Repair defects in the provided upstream modules and engineer a coupled, GPU-accelerated 4D semantic surgical scene reconstruction and real-time open-vocabulary 3D query engine in `/workspace/surg_scene_engine.py` (along with any needed improvements to `scene/`, `gaussian_renderer/`, `autoencoder/`, `utils/`, or `submodules/`).

Your implementation of `SurgicalSceneEngine` must:
1. Reconstruct deformable 4D surgical scenes (`reconstruct_scene`) into a genuine CUDA `scene.flexible_deform_model.GaussianModel` and a `torch.nn.Module` semantic compression `Autoencoder` using native CUDA differentiable Gaussian rasterization (`diff_gaussian_rasterization._C`), operating purely from observed RGB, noisy/incomplete metric depth, and unlabeled per-frame over-segmented 512-D vision-language region embeddings.
2. Render held-out novel camera viewpoints and unseen timestamps (`render_and_query`) to produce clean RGB, metric 3D depth (mm), and 3-channel compressed semantic feature maps, decode rendered features into 512-D space, compute canonical-phrase calibrated open-vocabulary relevancy maps and segmentation masks, and estimate 3D minimum Euclidean clinical safety clearances (mm) between queried surgical instruments and vulnerable critical anatomical structures.
3. Generalize robustly across non-stationary intra-operative regimes—including periodic soft-tissue deformation and viscoelastic traction, rapid articulated instrument motion and mid-sequence tool entry, wide novel-view 3D parallax, temporal dropout gaps and extrapolation, transient smoke plumes, arterial bleeding bursts, wet-tissue specular glare, depth dropouts/outliers/edge flyers, corrupted 2D vision-language regions, rare small critical anatomy, and time-evolving surface semantic zones.
4. Clear all hard invariants and all Dual-Lock pooled and worst-regime thresholds specified in `/workspace/CONTRACT.md` within the memory (`<= 1.5 GiB` VRAM, `<= 3.0 GiB` RSS) and real-time query throughput (`>= 40 FPS`) limits.

## Verification

Run the minimal public sanity check to validate imports, CUDA rasterization, output schema, and relevancy consistency:
```bash
python3 /workspace/smoke_check.py
```
The hidden grading suite will evaluate your workspace directly against 12 held-out clinical stress regimes under the exact dual-lock specification in `/workspace/CONTRACT.md`.
