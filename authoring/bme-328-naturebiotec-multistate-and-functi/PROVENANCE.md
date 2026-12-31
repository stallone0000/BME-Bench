# Private Stage 0 record

Sidney Lyayuga Lisanza et al. “Multistate and functional protein design using RoseTTAFold sequence space diffusion.” *Nature Biotechnology* 43(8), 1288–1298 (2025). [DOI 10.1038/s41587-024-02395-w](https://doi.org/10.1038/s41587-024-02395-w). [PubMed bibliographic record](https://pubmed.ncbi.nlm.nih.gov/39322764/).

The supplied 68-page PDF and text are the May 10, 2023 bioRxiv version, “Joint Generation of Protein Sequence and Structure with RoseTTAFold Sequence Space Diffusion,” [10.1101/2023.05.08.539766](https://doi.org/10.1101/2023.05.08.539766). All numbering below refers to this supplied full text. The journal citation and preprint have different author lists.

Official repository https://github.com/rosettacommons/protein_generator at verified HEAD `94b13b02f73f1cfe774ee72f69bbe5991363550d`. The README links to the journal DOI. The three local links point to the prefetched files and checkout. The checkout remained read-only.

## Paper and source correspondence

| Supplied full text | Repository at pinned HEAD |
|---|---|
| §§1.1, 3.1, Eq. (1), S1 | Sequence representation and perturbation in `utils/sampler.py` feature initialization and `model/diffusion.py` (schedule and q_sample). |
| §3.2, S1 | Joint prediction architecture in `model/RoseTTAFoldModel.py`, `model/Track_module.py` and `model/AuxiliaryPredictor.py`. The published training objective includes sequence classification and structural losses. The checkout supplies inference code and requires externally trained parameters. |
| §3.3, S2, Eqs. (1) and (2) | `utils/sampler.py` lines 646–675, 712–717, 771–795 and 807–892, and `utils/diff_utils.py` lines 215–264. The sampling path uses q_sample. The posterior comparison in Eq. (2) corresponds to q_posterior_mean_variance in `model/diffusion.py`. |
| §§1.3, 3.4, 3.6, Fig. 1E, S3 | Secondary structure labels in `utils/calc_dssp.py` and `utils/sampler.py` lines 983–1005. Multistate inference and weighted combination in the latter file at 1340–1371 and 1418–1462. The supplied example is `examples/multistate_args.json`. |
| §§1.2–1.3, 3.7–3.9 | The sampler tracks predicted confidence and writes coordinates. Independent refolding, backbone RMSD, confidence filters and experimental characterization are external evaluations. No patient safety or clinical intervention endpoint is defined. |

## Offline fit decision

Both CLI samplers pass through `inference.py:211`. The loader in `utils/sampler.py:208–261` raises MODEL NOT FOUND when its selected checkpoint is absent. Neither required SEQDIFF file was found in the checkout, shared storage or authorized ARM64 image. The image also lacked dgl, e3nn, icecream and opt_einsum. Direct HTTPS HEAD requests for the README links reported two files of about 921 MiB each. Only one is selected per run. No weights were downloaded. File size does not establish a VRAM violation.

A network-disabled, two-CPU Docker probe used the authorized image, GB10 and PyTorch 2.14.1+cu130 with the source mounted read-only. It timed only the first three submodules of the main IterBlock in `model/Track_module.py:357–359` on seeded random tensors, batch and alignment depth one, evaluation mode, no gradients, CUDA autocast. The probe used torch.einsum for the two-input contractions in place of the missing opt_einsum. Each GPU measurement used 80 calls with CUDA synchronization around the batch. After a warm-up batch the fastest of three batch means at lengths 110, 57 and 53 were 2.967, 1.277 and 1.171 ms respectively.

The example sets T=25 and sampling_temp=0.8, giving 20 iterations per trajectory per `utils/sampler.py:1057,1438`. With four network cycles, three states, the source default of 32 main blocks and one trajectory in each of ten regimes, the partial workload projects to 10 × 20 × 4 × 32 × (2.967 + 1.277 + 1.171) ms ≈ 138.6 s. The paper's 25 full steps project to 173.3 s. This excludes structure updates, extra blocks, refinement, I/O and scoring. The CPU probe was slower.

This is a screening estimate for the upstream configuration. Checkpoint metadata can override block counts, and no end-to-end latency or peak memory was measured. The available offline environment cannot initialize the learned model, and the example already projects over the 120 s allowance for a subset of its computation. A noise-only substitute would omit the learned joint predictor central to S2 and S3. Stage 0 stopped here.
