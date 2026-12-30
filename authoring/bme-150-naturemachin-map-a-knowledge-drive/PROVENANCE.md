# Provenance & Stage 0 Grounding — `bme-150-naturemachin-map-a-knowledge-drive`

> **PRIVATE AUTHORING RECORD** — Never copy into `tasks/bme-150-naturemachin-map-a-knowledge-drive/`.

## 1. Citation & Source Metadata

- **Task ID**: `bme-150-naturemachin-map-a-knowledge-drive`
- **Title**: *MAP: A Knowledge-driven Framework for Predicting Single-cell Responses for Unprofiled Drugs*
- **Authors**: Jinghao Feng, Ziheng Zhao, Xiaoman Zhang, Mingfei Liu, Jingyi Chen, Xingran Quan, Jian Zhang, Yanfeng Wang, Ya Zhang, Weidi Xie
- **Venue**: Nature Machine Intelligence (2026; bioRxiv preprint posted February 27, 2026)
- **Publication Year**: `2026`
- **DOI**: `10.1038/s42256-026-01286-w` (bioRxiv DOI: `10.64898/2026.02.25.708091`)
- **Paper URL**: `https://www.biorxiv.org/content/biorxiv/early/2026/02/27/2026.02.25.708091.full.pdf`
- **Official Repository**: `https://github.com/magic-ai4med/map`
- **Pinned Commit SHA**: `629ebdc1617eaf89825185a1512d772eccc3dc7e`
- **Subdomain / Theme**: `T10_TDST` (`Theme 10: Therapeutic and Diagnostic Technologies`)
- **Assigned Stack / Base Image**: `physics-robotics` (`bmebench-base-physics-robotics:arm64`)

## 2. Paper Sections / Equations / Algorithms ↔ Upstream Repo Files Mapping

| Paper Section / Equation | Mechanism Described in Paper | Upstream Repository File(s) & Line Reference | Status / External Dependency |
| --- | --- | --- | --- |
| §4.2 Knowledge Graph Construction (MAP-KG: 187,089 drugs, 22,924 genes, 694,246 triplets from 14 databases) | Drug nodes (PubChem ID, SMILES, MOA/text), Gene nodes (Ensembl ID, sequence/ESM-2, functional text), directed Drug–Gene & Gene–Gene text-annotated edges | `MAP-KG/data/dataload.py` (`DrugGeneKG_Dataset`); paths in `MAP-KG/train_resume.py:25-27` | External dataset hosted on HuggingFace (`RainGate/MAP-KG`); zero CSVs bundled in repo |
| §4.3 Eq. (2) Intra-node multimodal encoding ($\Phi_{\text{text}}, \Phi_{\text{mol}}, \Phi_{\text{seq}}$) | Frozen MoleculeSTM (`MegaMolBART`) + frozen ESM-2 (`5120`-dim gene table) + BioBERT (`dmis-lab/biobert-v1.1`), each adapted via trainable `ResidualProjector` | `MAP-KG/model/model.py:12-52, 86-230` (`esm2_mapping`, `ResidualProjector`, `DrugGeneModel.encode_text/encode_smiles`); `MAP-KG/model/mega_molbart/STMencoder_ddp.py` | Requires external `dmis-lab/biobert-v1.1` (~420 MiB), `Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt` (19,790×5,120 ≈ 386.5 MiB), `molecule_model.pth`, and **missing** `bart_vocab.txt` |
| §4.3 Eq. (3)–(4) Inter-node relation encoding & order-sensitive composition $\phi_{\text{rc}}$ | Relation text encoded by $\Phi_{\text{text}}$; directed order-sensitive fusion $z_{i\to j} = \phi_{\text{rc}}([z_i, z_{ij}])$ and $z_{j\leftarrow i} = \phi_{\text{rc}}([z_{ij}, z_j])$ | `MAP-KG/model/model.py:55-83, 297-318` (`GatedFusion`, stochastic `mode_threshold=0.5` switch in `DrugGeneModel.forward`) | Coupled directly to `DrugGeneModel` multimodal foundation encoders |
| §4.3 Eq. (5) Symmetric InfoNCE contrastive pretraining | Symmetric contrastive loss aligning entity names with intra-node attributes and inter-node relation-conditioned neighbors | `MAP-KG/model/model.py:265-367` (`SoftCrossEntropy`, multi-positive normalized label matrix); `MAP-KG/train_resume.py` | 200-epoch multi-GPU DDP training resuming from external `./checkpoints/kg_v3/best_model.pt` |
| §4.4 Eq. (6) Single-cell foundation model encoding ($\Phi_{\text{scfm}}$ = STATE SE-600M) | Encodes unperturbed cell `x` (top `L=2048` genes, soft-binned counts) into gene-level tokens `T` and cell embedding `h` | `MAP/model/model.py:26-158` (`MAPmodel`, `load_se_ckpt`), `MAP/model/se.py` (`StateEmbeddingModel`), `MAP/configs/se600m.yaml` | Requires external `se600m.safetensors` (~600M params, ~2.24 GiB FP32) and ESM-2 embedding table; `MAP/model/model.py:7` also has a broken import of missing `model.pert_ca` |
| §4.4 Eq. (7)–(9) Knowledge-guided perturbation prediction ($\phi_{\text{fuse}}, \Phi_{\text{enc}}, \phi_{\text{dec}}$) | Fuses SE gene tokens with ESM-2 tokens via `ResidualProjector`, encodes SMILES via frozen `KGSmilesEncoder_v3`, runs 4-layer bidirectional Llama transformer (`LlamaBidirectionalModel`), decodes 2,000 HVGs via `LatentToGeneDecoder` | `MAP/model/pert.py:13-138` (`PerturbationEncoder`), `MAP/model/smiles_kg_encoder_v3.py`, `MAP/model/components.py`, `MAP/model/transformer_encoder.py`, `MAP/model/gene_decoders.py` | Hardcodes external `ckpt_path = "path/to/your/pretrained/kg/encoder/best_model.pt"` (`MAP/model/pert.py:41`) and `/mnt/petrelfs/fengjinghao/molecule_model.pth` + missing `bart_vocab.txt` (`STMencoder_ddp.py:16-17`); `encode_drug()` ignores dose scaling and calls `exit()` for non-`MAP-KG` names (breaking `MAP/demo.py:85`) |
| §4.4 Eq. (10)–(12) Dual-space pseudobulk supervision ($\mathcal{L}_{\text{pert}} = \mathcal{L}_{\text{expr}} + \lambda \mathcal{L}_{\text{emb}}$) | Bulk-mean MSE in both STATE latent embedding space and 2,000-HVG expression space | `MAP/train.py:70-84`, `MAP/train_nips.py`, `MAP/train_sciplex.py`, `MAP/train_combosciplex.py`, `MAP/train.sh` | 8-GPU DDP (`torchrun --nproc_per_node=8`) for 100 epochs on Tahoe-100M / OP3 / SciPlex3 (`README.md:27`: *"at least 4 TB storage"*); three scripts import missing dataset modules (`ds_nips_lora_se`, `ds_sciplex_lora_se`, `ds_combosciplex_lora_se`) |
| §2.1, §2.2–2.4, Appendix A.3 Evaluation metrics & GSEA screening | Pseudobulk Pearson $\Delta$ (HVG & top-50 DEG via Welch's t-test), Direction Accuracy, Manhattan-distance Perturbation Discrimination Score (PDS) | `MAP/evaluate/eval_utils.py`, `MAP/evaluate/eval_multi_cell.py`, `MAP/evaluate/eval_tahoe.py`, `MAP/evaluate/eval_combosciplex.py` | Metric scripts only (no GSEA screening script in repo) |

## 3. Stage 0 Strict Strong-Fit Gate Decision: `SKIP_NON_FIT`

This paper/repository **FAILS** the Stage 0 Strict Strong-Fit Gate on multiple independent, blocking grounds:

1. **Mandatory Multi-GB External Pretrained Foundation Checkpoints & 4 TB Datasets (Unrunnable Offline Within `<= 3.0 GiB` RAM+VRAM)**:
   - Zero pretrained weights, vocabularies, or KG CSVs are bundled in commit `629ebdc1617eaf89825185a1512d772eccc3dc7e` (only `MAP/data/minimal_dataset.zip`, 162 KiB compressed, containing raw control gene IDs/expressions for `CVCL_0023` for `demo.py`).
   - Running the core MAP pipeline (`MAP/model/model.py` + `MAP/model/pert.py` + `MAP-KG/model/model.py`) strictly depends on externally hosted foundation models (`README.md:25-33, 62`):
     - **STATE SE-600M** (`se600m.safetensors`, 600M parameters, ~2.24 GiB FP32 weights alone, `nlayers=16, d_model=2048, token_dim=5120, pad_length=2048`),
     - **ESM-2-15B precomputed gene table** (`Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt`, `19,790 × 5,120` ≈ 386.5 MiB FP32),
     - **BioBERT** (`dmis-lab/biobert-v1.1`, ~110M params ≈ 420 MiB FP32 via HuggingFace online download),
     - **MoleculeSTM / MegaMolBART** (`molecule_model.pth`, hardcoded `/mnt/petrelfs/fengjinghao/molecule_model.pth`),
     - **Pretrained MAP-KG checkpoint** (`best_model.pt`) and **MAP-KG** (`187k` drugs, `694k` edges) + **Tahoe-100M / OP3 / SciPlex3** (`4 TB` storage, 8-GPU DDP training).
   - Combined weights + activations for `L=2048` sequences over `set_size=24` cells violate the `<= 3.0 GiB` RAM+VRAM and `<= 2.0 GiB` GPU VRAM limits and cannot execute offline without external downloads.

2. **Missing Core Source & Asset Files in Upstream Repo**:
   - `MAP/model/model.py:7` imports `model.pert_ca.PerturbationEncoder_ca` — `MAP/model/pert_ca.py` is absent from the repository.
   - `MAP/model/mega_molbart/STMencoder_ddp.py:17` and `MAP-KG/model/mega_molbart/STMencoder_ddp.py` require `bart_vocab.txt`, which is absent from the entire repository.
   - `MAP/train_nips.py:22`, `MAP/train_sciplex.py:22`, and `MAP/train_combosciplex.py:25` import `data.ds_nips_lora_se`, `data.ds_sciplex_lora_se`, and `data.ds_combosciplex_lora_se`, none of which exist in `MAP/data/`.
   - `MAP/demo.py:85` passes `smile_encoder="PrimeKG_ver1"`, causing `MAP/model/pert.py:114-121` to immediately call `exit()`.

3. **No Deterministic Standalone BME Engine Independent of Foundation-Model Fine-Tuning (Anti-Kaggle / Anti-Toy Doctrine)**:
   - Outside the frozen external foundation models (BioBERT, ESM-2, MoleculeSTM, STATE SE-600M), the repo consists of standard PyTorch MLP projectors (`ResidualProjector`, `GatedFusion`, `LatentToGeneDecoder`), a 4-layer HuggingFace `LlamaModel` wrapper, DDP training loops, and metric utilities.
   - Force-fitting this into an offline `<= 3 GiB` container would require replacing all foundation models and atlases with tiny synthetic tensors and running a stochastic PyTorch `model.fit()` exercise — explicitly prohibited by Stage 0 Gate bullet 3, Stage 1 Banned #2, and Stage 2 Law 2.
   - Additionally, the assigned base image `bmebench-base-physics-robotics:arm64` lacks the repo's core ML/cheminformatics/scRNA-seq packages (`transformers`, `rdkit`, `scanpy`, `anndata`, `lightning`, `omegaconf`, `datasets`).
