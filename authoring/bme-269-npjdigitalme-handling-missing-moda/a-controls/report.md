# Round 2 engineering report

## Scope and evidence

This is one CPU task in T11_BHI on the neuro-signal stack. It starts at the cached descriptor boundary of the lung cancer survival pipeline. I verified local upstream HEAD `b0331b68cf1a586e095198018de6144206f282ac` and checked the gather/scatter path in `CMC_utils/models/generic/multimodal_model.py` and the Cox module in `CMC_utils/losses/survival_losses.py`. See `PROVENANCE.md` for the evidence map and accompanying noncommercial attribution. The public backbone is byte-identical to the Round 1 archive. Each audit replays the missingness-aware attention, branch gathering, fusion and fixed readout on both central and restored arrays. Withdrawal triggers six additional forward evaluations per center. The adapted torch loss and independent tied-risk calibration checks remain mandatory.

The compact descriptors, local measurement process, paired panel, batch histories and outcome clocks are synthetic benchmark extensions. No claim is made about clinical performance or reproduction of the paper's endpoints. The system uses no downloaded data, patient records, GPU or external model weights.

## How the inference problem changed

A center exports 20 consecutive batches. A complete panel of 40 paired profiles accompanies each batch of 128 patients. Gains and offsets jump by channel and batch after extraction. Version tags remain missing and shared across a patient's three streams. The local version changes mixing and technical covariance. Patient severity shifts by batch and influences assignment as well as loss of CT, slides and coordinates. Paired profiles can themselves be faulty. Global calibration averages incompatible scales. Patient-only recentering can erase genuine referral changes.

The central system now contains genuine signed focal deviations that can resemble local extraction failures. A focal deviation passes through the version's channel mixer, a fault occurs downstream, and the same batch normalization acts on both. Both events can affect the same profile. Their evidence may be masked. This creates a direct trade-off between repairing failures and preserving genuine abnormalities. A dedicated Focal axis replaces historical ordering. Preserve, Repair and Focal partition the observed support. Survival scores calibrated risk at three horizons, and Withdrawal measures whether that risk still depends on the correct branch. The service never imputes a missing stream for scoring.

There are four stress regimes with eight independent centers each. Each suite has 25,600 paired panel rows and 81,920 patients. The first eight patient batches per center form the historical cohort. The other twelve form the evaluation cohort. This is an offline batch audit with an explicit two-core, summed peak memory and wall-clock budget. There is no causal streaming claim.

## Reference and adversarial development

The reference estimates a robust central subspace. Within-batch contrasts initialize the version split. The panel fit alternates robust channel transfer estimates, version-specific technical directions, assignments and per-batch gain and offset estimates. On each incomplete patient the solver compares both versions, marginalizes continuous factors and estimates sparse changes in both coordinate systems. Accelerated shrinkage proposes supports. Conditional rank-one updates can remove and replace earlier choices, with competing penalties and a per-stream focal constraint. It retains central changes in the reconstruction and restores the input mask. Cox calibration uses the bounded score equation and tied Breslow increments. No seed, generator, label, regime ID or patient truth enters restoration.

An early greedy fit produced pooled repair error 0.419. Conditional replacement lowered it to 0.242. A competent two-dictionary sparse solver then **passed** the provisional gate with 0.253 repair error and better focal fidelity. That control remains unchanged. Its success motivated the combined support search and a new measurement of attainable errors across all five axes. The pre-final validation draw was retired to development after inspecting its margins. No failed control was created by removing calibration or forcing an exception.

## Control provenance

* `r1_winner` replays the ten file-writing fragments in the successful trial's recorded command sequence. The trial had no exported final file. Each fragment was independently matched verbatim to its command in `agent/codex.txt`. Only unrelated backups and test launches were excluded. The private `replay` script reconstructs and compares the file in a temporary directory. `source.json` records the trial, source digest and command IDs. The reconstructed SHA-256 is `14a2a583442b1a0a4e5e1296f29889dfc3a722fab78591e70bade58635f75733`. It receives the same three arguments and uses its own Cox implementation. It infers latent version mixtures and full covariance with repeated patient fits, while treating the transfer as constant across export batches.
* `strong_competent_baseline` shares the robust panel, batch, mixer, technical and biological estimates. It uses 80 accelerated proximal steps per version with adaptive reweighting, masked factor solves, sparse recovery in both coordinate systems, version selection and exact Cox calibration.
* `decoupled_or_static` uses the supported single-stream path, robust low-rank fitting and residual reweighting. `standalone_bypass` uses a standalone multi-output ridge predictor trained on paired measurements with median fill and clipping. Both retain exact calibration and the original observation mask.
* `nop` runs the untouched starter. A byte comparison precedes launch.

