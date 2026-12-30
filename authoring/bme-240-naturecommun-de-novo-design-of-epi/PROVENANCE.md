# Private Stage 0 assessment

Fandi Wu et al., [De novo design of epitope-specific antibodies via a structure-driven computational workflow](https://doi.org/10.1038/s41467-025-67361-9), *Nature Communications* **17**, 625 (2026). The [publisher](https://www.nature.com/articles/s41467-025-67361-9) gives 10 December 2025 as the online publication date, accounting for the 2025 seed year. Its Code availability statement identifies the repository below.

The prefetched PDF and text contain Wu et al., [Fast and accurate modeling and design of antibody-antigen complex using tFold](https://doi.org/10.1101/2024.02.05.578892), bioRxiv, posted 8 February 2024. The repository README also cites this version. All section, equation, algorithm and text line references below use this local version. The journal article has a different title and scope.

Repository [tencentai4s/tfold](https://github.com/tencentai4s/tfold) at verified HEAD `7de0a752edf6f2e71a7fc953710f49ae9dea2dee`. The three local links point to the prefetched originals.

## Source correspondence

| Local paper | Files relative to the pinned checkout | Scope |
|---|---|---|
| §4.3.1, lines 873–883, Appendix C.4.1, Algorithm 1 | `tfold/model/arch/core/ppi_model.py`, `tfold/model/arch/core/complex_structure_model.py` | 650M-parameter representation model and antibody structure prediction |
| §§4.4–4.4.1, C.5.1, Algorithm 8, lines 3332–3367 | `tfold/deploy/ag_predictor.py`, `tfold/deploy/psp_featurizer.py`, `tfold/model/arch/ag_model/model.py` | Pretrained feature dependencies and complex prediction |
| §4.4.2, C.5.2, Fig. C4, Algorithms 9–11 | `tfold/model/arch/core/mono_to_multimer.py`, `tfold/model/module/evoformer/outer_product_mean.py`, `tfold/model/module/attention/cross_attention.py` | Learned feature fusion operators |
| §4.4.3, C.5.3, Algorithm 12 | `projects/tfold_ag/gen_icf_feat.py`, `tfold/model/layer/embedding/contact_embedding.py` | Optional inter-chain restraints |
| §4.5, C.5.4–5, Eqs. C7–C11 | `projects/tfold_ag/generate.py`, `tfold/deploy/ag_predictor.py`, `tfold/model/arch/core/docking_model.py` | Coordinate and sequence outputs corresponding to the training objectives. C9–C10 concern ligand and interface alignment errors and C11 concerns masked sequence recovery. These are training losses, not a released substitute for trained inference. |
| §§2.1–2.4, 3.3, 4.2 and C.7.3 | `tfold/model/arch/core/module/head/ptm_head.py`, `tfold/model/arch/core/module/head/plddt_head.py` | Predicted confidence. The paper separately evaluates backbone RMSD, DockQ, success rate, TM-score and overall/contact sequence recovery. It reports screening false positives and limitations of confidence as evidence of affinity. These are computational endpoints without a clinical safety guarantee. |

## Mandatory skip

The checkout contains substantive code. The design path at `projects/tfold_ag/generate.py:127–137` constructs the complete predictor before processing any example. `tfold/deploy/ag_predictor.py:22–30` retains all three components. The [checkpoint manifest](https://zenodo.org/records/12602915) lists ESM-PPI at 2.6 GB, AlphaFold 4 pTM at 373.6 MB and one tFold-Ag model at 320.1 or 320.3 MB. No matching checkpoints were found in the checkout or shared models directory. `tfold/model/pretrain.py:60–85` downloads missing files. Precomputed example alignments do not contain model weights.

The decisive issue is peak memory. `PPIModel` inherits `tfold/model/arch/base_model.py:26–33` which loads a CPU state dictionary, constructs the model and copies the weights while the dictionary is still live. At default FP32, 650 million parameters × 4 bytes ≈ 2.42 GiB. The state and model together require approximately 4.84 GiB before activations, other components or interpreter overhead. This allocation precedes device transfer and chunking. Even one FP32 copy exceeds the 2 GiB GPU limit. This is a source-based estimate for the released loader, not measured RSS or a claim about all possible implementations.

The specification excludes loading multi-GB foundation checkpoints. Using only auxiliary geometry or random weights would omit the pretrained mechanism in Algorithm 8 and §4.5. Stopped at Stage 0 without downloading weights, building an image or creating a task.
