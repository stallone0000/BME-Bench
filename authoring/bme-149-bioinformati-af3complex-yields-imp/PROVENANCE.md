# Provenance — `bme-149-bioinformati-af3complex-yields-imp`

## Paper & Official Repository Citation
- **Title**: AF3Complex Yields Improved Structural Predictions of Protein Complexes
- **Authors**: Jonathan Feldman, Jeffrey Skolnick (Georgia Institute of Technology)
- **Venue / Year**: *Bioinformatics*, 2025 (DOI: `10.1093/bioinformatics/btaf432`; bioRxiv preprint `10.1101/2025.02.27.640585`, posted March 3, 2025)
- **Official Repository**: `https://github.com/jfeldman34/af3complex`
- **Pinned Commit SHA**: `e7be847db2895213b7a5cce151a0722de60b94bf` (tag `v1.2.1`)
- **Subdomain / Stack**: `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`)

## Paper Sections / Equations / Algorithms ↔ Upstream Repo Files Mapping

| Paper Section / Equation / Mechanism | Upstream Repo File(s) & Symbols |
|---|---|
| **Methods — AF3Complex Pipeline Overview**: Unpaired-only MSA generation omitting paired MSAs | `src/alphafold3/common/folding_input.py` (`ProteinChain.paired_msa: Final[str] = ""`, L112–113); `src/alphafold3/data/pipeline.py` (`_get_protein_msa_and_templates_unpaired_only`, L70–155; `DataPipeline.process_protein_chain`, L416–446); `run_feature_generation.py` (locking wrapper invoking `run_intermediate.py --norun_inference`) |
| **Methods — AF3Complex Predictive Metrics (Eq. 1 `piTM`, Eq. 2 `d0(I)`, Eq. 3 `pIS`, clash penalty)** | `src/alphafold3/model/diffusion/confidence_head.py` (exposes `pae_logits`, `bin_centers`, `asym_id`, L215–244); `src/alphafold3/model/confidences.py` (`predicted_tm_score_for_IS`, `predicted_interface_tm_score`, `make_tm_score_masks`, `predicted_interface_score`, `get_residue_and_contact_masks`, `calculate_interface_score`, `get_IS_ranking_score`, `has_clash`, L134–197, L678–1013); `src/alphafold3/model/diffusion/model.py` (`_compute_pitm`, `_compute_pIS`, `Diffuser.get_inference_result`, L142–195, L427–575) |
| **Methods — Purposeful Ligand/Ion Omission & Confidence Selection**: Dual inference (with vs. without ligands/ions) keeping higher `ranking_score` | `run_af3complex_inference.py` (L125–218: invokes `run_intermediate.py --norun_data_pipeline` with original JSON and with `'ligand'` entries stripped from `sequences`, compares `ranking_score` in `*_summary_confidences.json`) |
| **Base Structure Prediction Backbone** | Full fork of Google DeepMind AlphaFold 3 (`run_intermediate.py`, `src/alphafold3/**`, `CMakeLists.txt`, `fetch_databases.sh`) |

## Stage 0 Strong-Fit Gate Verdict: `SKIP_NON_FIT`

The repository fails the Stage 0 Strong-Fit Gate on multiple independent, hard criteria and MUST be skipped rather than force-fit:

1. **Gated Proprietary Foundation Model Weights Required**: AF3Complex is a lightweight downstream patch (~150 LOC of changes across 6 files) around Google DeepMind's AlphaFold 3 JAX/Haiku diffusion model. `README.md` (L16–22) and `docs/installation.md` (L114–118) confirm AlphaFold 3 weights are proprietary and manually gated via Google DeepMind's request form (`WEIGHTS_TERMS_OF_USE.md`). As the paper notes (p. 5), `pIS` and all structural predictions are wholly reliant on the trained AlphaFold 3 weights and confidence head.
2. **630 GB External Databases & 64–80 GB RAM/VRAM Footprint**: `fetch_databases.sh`, `docs/installation.md` (L68–79), and `docs/performance.md` require ~252 GB compressed / 630 GB uncompressed genetic & PDB databases, >= 64 GB host RAM, and an 80 GB NVIDIA A100/H100 GPU, incompatible with offline deterministic execution inside a `<= 3 GiB` RAM+VRAM container.
3. **Incompatible ARM64/CUDA13 Stack & Online C++ Build**: `pyproject.toml` pins `jax==0.4.34`, `jax[cuda12]==0.4.34`, `dm-haiku==0.0.13`, `jax-triton==0.2.0`, `triton==3.1.0` targeting `manylinux_x86_64`, and `CMakeLists.txt` uses online `FetchContent` for 5 C++ repositories (`abseil-cpp`, `pybind11`, `pybind11_abseil`, `libcifpp`, `dssp`) to compile `alphafold3.cpp`. Verified directly in `bmebench-base-compbio-gpu:arm64` (`linux/arm64`, Python 3.12, PyTorch 2.14+cu130): `jax`, `haiku`, `absl`, `chex`, `tree`, `zstandard`, `jackhmmer`, `nhmmer`, `hmmalign`, `hmmsearch`, `hmmbuild`, and `mkdssp` are all absent.
4. **No Standalone Non-AF3 Algorithmic Engine**: Without the AlphaFold 3 neural backbone and weights, AF3Complex's own additions reduce to setting `paired_msa = ""`, a ~40-line `pIS`/`piTM` post-processing formula ported from AF2Complex (2022) over precomputed `pae_logits`, and an `if score > score_wo` directory swap. Attempting to build a task without AlphaFold 3 would either fabricate a toy post-processing puzzle or discard the upstream codebase to invent an unrelated problem.
