# Private Stage 0 assessment

The seed identifies He, S. et al. “Towards generalizable AI in medicine via Generalist–Specialist Collaboration.” *Nature Biomedical Engineering* (2026). https://doi.org/10.1038/s41551-026-01653-3

The supplied full text is the earlier manuscript “GSCo: Towards Generalizable AI in Medicine via Generalist-Specialist Collaboration,” arXiv:2404.15127v2, 4 November 2024, https://arxiv.org/pdf/2404.15127.pdf. Section, figure, page and text line references below refer to this version. The journal metadata comes from the seed and the repository links the same journal article.

Official repository https://github.com/sunanhe/meddr at verified HEAD `2136a4cb95a582200b34a3cfab3db5f32898df56`. The three symlinks point to the prefetched sources.

## Paper to implementation

| Manuscript location | Operation and repository evidence |
|---|---|
| §§1, 4, Figs. 1, 6–7, pp. 22–24, 26 | Diagnosis-guided reports and image descriptions augment instruction tuning. The training objective is language modeling. `finetune.py:575–604,713` loads the pretrained components and invokes training. `src/model/internvl_chat/modeling_internvl_chat.py:71–93,137–150` implements adapters and shifted-token cross entropy. Training a small adapter retains the frozen backbone. |
| §4, Mixture-of-Expert Diagnosis, Fig. 8, pp. 24–25 | Specialist classifications supply prompt context. `inference_specialist.py:85–99,118–155` loads the classifier and obtains predictions. `inference_gsco.py:74–81` inserts supplied specialist labels from moed alongside retrieved labels from rad. |
| §4, Retrieval-Augmented Diagnosis, Fig. 9, pp. 24–26 | Top-k by cosine similarity of visual query and indexed training features. `inference_specialist.py:198–230,254–263` constructs the feature index. `src/utils/specialist.py:318–341` queries normalized features and returns cosine distances, indices and labels. The collaborative script expects preassembled metadata at `data/pcam200_meta.json`, absent from this revision. |
| §4, Collaborative Inference and Implementation Details, pp. 24–26, text lines 2271–2298, 2460–2483 | The 448×448 image and both sources of guidance enter MedDr. `inference_gsco.sh` selects Sunanhe/MedDr_0401. `inference_gsco.py:62–84,93–137,193–197` prepares the prompt and pixels, loads the checkpoint and calls chat with sampling disabled. `src/model/internvl_chat/modeling_internvl_chat.py:176–272` extracts image features, inserts them at visual token positions and runs language generation for the actual answer. |
| §§2, 4, pp. 8–9, 31–33 | 28 datasets spanning 20 diagnostic datasets, six VQA and two report datasets. Domain membership follows training split inclusion. Unnumbered equations give accuracy as mean exact match and F1 as the harmonic mean of precision and recall. Binary diagnosis uses accuracy and multiclass/multilabel reporting emphasizes macro-F1. VQA additionally uses token recall and BLEU, reports use overlap and model-based measures. `src/utils/specialist.py:344–370` provides specialist accuracy/AUC helpers. `inference_gsco.py:100–165` exports PCam200 answers and annotations, without the full paper scoring suite. |
| §3, pp. 20–21, text lines 2100–2130 | The discussion highlights confidentiality, uncertain retrieval fidelity and the need for clinical validation. The PCam200 prompt in `inference_gsco.py` requests one of two diagnoses. No clinical safety threshold or independent decision rule is specified there. |

## Binding failure

The paper assigns the final decision to the 6B vision + 34B language model. The upstream loader places BF16 weights on CUDA, approximately 40 billion × 2 bytes / 2^30 = 74.5 GiB before activations. README.md line 155 explicitly specifies at least one 80 GB GPU for collaborative evaluation. Even the 6B vision component alone would take about 11.2 GiB in BF16. Neither synthetic images nor cached specialist outputs remove the required generalist. A nearest-neighbor vote would evaluate a different method. The source-level bound exceeds both resource limits, so Stage 0 ended without downloading weights, launching a container or creating a task.
