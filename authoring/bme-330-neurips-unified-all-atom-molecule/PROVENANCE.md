# Private Stage 0 record

Matthieu Kirchmeyer, Pedro O. Pinheiro, Emma Willett, Karolis Martinkus, Joseph Kleinhenz, Emily K. Makowski, Andrew M. Watkins, Vladimir Gligorijevic, Richard Bonneau and Saeed Saremi. “Unified all-atom molecule generation with neural fields.” 39th Conference on Neural Information Processing Systems (NeurIPS 2025). [Paper, arXiv:2511.15906v1](https://arxiv.org/pdf/2511.15906v1.pdf), 19 November 2025. No DOI in seed.

[Official repository](https://github.com/prescient-design/funcbind) linked on paper p. 1. Verified local HEAD `fe6c715ffaba1d42665ef7aea31079115e9b89b4`. The three local links point directly to the prefetched sources. Paths below are relative to `upstream-repo/funcbind/`.

| Paper | Implementation |
| --- | --- |
| §3.1, App. B.1 Eq. (4) | `dataset/field_maker.py`, FieldMaker.compute_occupancies. Per-element complement of the product of unoccupied fractions, radius scale 0.93, exponent cutoff 10 in code. Eight element channels, paper domain 32 Å per side. |
| §3.1 Eq. (1), Fig. 1, App. B.2 | `models/encoder.py`, `models/decoder.py` (get_code_spatial, Decoder.forward), `models/mfn.py`, `train_nf.py:216–227`. Spatial latent, local field reconstruction and posterior KL. |
| §3.2.1 Eq. (2), Fig. 2, App. B.3 | `models/denoiser.py` (FuncBind.forward), `models/unet3d.py`, `train_fb.py:422–436`. Receptor, modality and noise conditioning, preconditioning and variance-weighted latent denoising loss. |
| §3.2.2 Eq. (3), App. B.4.1–2 Eq. (5) and multimeasurement score | `models/denoiser.py:102–117` (score), `sampling/_diffusion.py` (sigma_grid, integrate_heun), `sampling/_walkjump.py`, `sampling/_multi_measurement_walk_jump.py` (MeanConditionedScoreModel), `sampling/mcmc/_baoab.py`. Both sampler families depend on a trained score. |
| §3.3 | `models/decoder.py` (render_code, find_peaks_batched, _refine_coords_batch), `utils/utils_convert.py`, `utils/reconstruct.py`. Render at 0.25 Å, detect and refine peaks, recover bonds. |
| §§4.1–4.3, Apps. C–E | `metrics/metrics_crossdocked.py` (ligand docking and chemistry), `metrics/metrics_ab.py` (loop recovery and geometry), `metrics/metrics_mcpp.py` and `metrics/NCAA_lib.py` (macrocycles, residues and geometry). The experimental binding validation in App. C.2 is outside the software evaluation. |

§4.3 flags short bonds below 0.8 Å and invalid O–O or N–N bonds in the residue analysis. §5 and App. A distinguish computational scores from experimental and clinical validation. Accurate interfaces are assumed. Synthesizability and antibody developability remain limitations.

## Fit decision

Skip under the mandatory memory gate. §4 and App. B.3 report a 5B denoiser. At two bytes per parameter that is approximately 9.31 GiB before field models, activations or runtime. This is a static estimate. No model was downloaded or loaded.

The source independently supports the decision. All supplied sampling YAMLs select fb_unified. `sample_fb.py:65–71` requires CUDA and invokes `utils/utils_fb.py:112–146`, which loads checkpoint.pth.tar and model.pt and constructs the full network before processing inputs. Neither checkpoint is in the clone. README §3a directs users to external weights.

App. B.3 describes eight blocks. The sole bundled denoiser YAML, `configs/denoiser/unet_edm2_XXXL.yaml`, specifies three blocks per resolution. Even using that configuration, `models/unet3d.py:126–129,243–244,310–354` allocates two square 3³ convolutions per regular encoder block and at least one per regular decoder block. Counting only these tensors gives (2×3 + 4) × 27 × (512² + 1024² + 1536² + 2048²) = 2,123,366,400 parameters, or 3.955 GiB at 16 bits. This subset already exceeds both limits. The actual sampling architecture is read from the checkpoint.

A smaller phantom changes input size but leaves the parameter storage unchanged. Running occupancy rendering and peak extraction in isolation would omit the trained target-conditioned generator central to §§3.1–3.2. No task or Docker image was created.
