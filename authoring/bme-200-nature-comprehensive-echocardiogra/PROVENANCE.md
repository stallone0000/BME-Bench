# Private Stage 0 record

## Sources

Milos Vukadinovic, I-Min Chiu, Xiu Tang, Neal Yuan, Tien-Yu Chen, Paul Cheng, Debiao Li, Susan Cheng, Bryan He & David Ouyang. “Comprehensive echocardiogram evaluation with view primed vision language AI.” *Nature* **650** (8103), 970–977 (2026). [DOI](https://doi.org/10.1038/s41586-025-09850-x) · [Crossref metadata](https://api.crossref.org/works/10.1038/s41586-025-09850-x).

The linked [prefetched full text](https://arxiv.org/pdf/2410.09704.pdf) is the earlier manuscript “EchoPrime: Multi-Video View-Informed Vision-Language Model for Comprehensive Echocardiography Interpretation”. Its byline differs from the journal publication. The section names, counts and figure references below use that manuscript. It describes the operators in prose without numbered equations.

[Official repository](https://github.com/echonet/echoprime) at seed commit `890d979c77431c55bad530821a0f302ad986d0cb`. The prefetched tree has no Git metadata. The three local links point directly into the prefetched bundle.

## Paper and implementation

| Manuscript section | Corresponding source and limits |
| --- | --- |
| Methods, Dataset and cohort curation and Contrastive Visual-Language Training, Fig. 1B | `echo_prime/model.py:68–75,93–175` and `utils/utils.py:251–269,339–423` handle cine masking, cropping, normalization and sampling. Default input uses 16 frames at stride 2 and 224 × 224 pixels. The implementation also supports rate adjustment and zero padding. |
| Contrastive Visual-Language Training | `echo_prime/model.py:44–52,220–244,435–end` and `load_for_finetuning.py` define or load the video and text branches projecting to 512 dimensions. The scaled dot-product matching loss against the batch identity for 32 distinct studies and the two training phases are described only in the paper. |
| Multiple Instance Learning for Anatomical Attention, Figs. 1C and 3 | `echo_prime/model.py:54–64,78–81,246–302,400–416` and `assets/MIL_weights.csv`. The manuscript describes 58 views and learned attention. The release classifies the first frame into 11 coarse views, appends the one-hot vector and uses 15 section-specific weight rows. No attention training loop is included. |
| Cross-Modal Retrieval, Table 3 and Retrieval Augmented Interpretation | `echo_prime/model.py:83–91,360–433`. The manuscript evaluates cosine ranking and Recall@K in both directions using study means. The clinical inference path normalizes weighted video sums by section, computes candidate dot products and pools available phenotype values over the top 50 with a NaN-aware mean. Text generation instead searches for a matching section. See also `utils/utils.py:95–108,205–228`. |
| Evaluation and Benchmarking, Table 2 and Discussion | `utils/utils.py:109–159` and `assets/per_section.json` implement phrase and number extraction. The manuscript evaluates 17 binary and two continuous features on patient-separated internal and external TTE cohorts using AUROC, R² and absolute error. Graded disease counts as positive from moderate severity. The repository lacks these validation cohorts and the probing and transfer-learning experiments. The authors call for broader validation and clinical trials before clinical use. |

## Strong-fit decision

The inference code is substantive. The checkout contains neither the trained checkpoints required at lines 45 and 54 nor the report, label and embedding data required at lines 84–90. The [v1.0.0 release](https://github.com/echonet/EchoPrime/releases/tag/v1.0.0) lists a 1,338,009,590-byte model archive and two 1,260,213,315-byte embedding files. Only the first 4,096 bytes of each embedding file were inspected using HTTP range reads and pickle opcode inspection without deserialization. Each declares CPU FloatStorage with 315,053,056 elements and shape (615338, 512).

At lines 85–87 both input tensors remain live when torch.cat creates its output. Their combined storage with the output is 4 × 315,053,056 × 4 = 5,040,848,896 bytes (4.69 GiB), before model parameters, reports or activations. This is a storage calculation for the released constructor, not a measured runtime peak. Streaming could change that allocation but would still require the missing learned assets. A reduced synthetic bank alone cannot encode ultrasound into the learned report space. The supplied academic LICENSE paragraph 2 separately prohibits further transfer of the software and derivatives, which prevents the requested vendored handoff under those terms.

Stopped at Stage 0. No source was copied, task built or controls run.
