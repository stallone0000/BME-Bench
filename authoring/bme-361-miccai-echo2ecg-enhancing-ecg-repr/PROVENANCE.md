# Private grounding

Michelle Espranita Liman, Özgün Turgut, Alexander Müller, Eimo Martens, Daniel Rueckert and Philip Müller. *Echo2ECG: Enhancing ECG Representations with Cardiac Morphology from Multi-View Echos*. MICCAI 2026 (venue and year per seed). Full text read from the linked 11-page arXiv:2603.08505v2, 11 June 2026, https://arxiv.org/pdf/2603.08505v2.pdf . No DOI supplied.

Official https://github.com/michelleespranita/echo2ecg at be93185df6d8e642f0effbb502c605932ddd2dba (verified local HEAD). The three symlinks point to the prefetch. The accompanying upstream license is retained here in the private distribution. Keep the notice with the source when redistributing.

| Paper | Repository | Benchmark boundary |
|---|---|---|
| §3.1, Fig. 1 and §4.1 | ecg/models/ECGEncoder.py, ecg/data_processing/processing.py (process_ecg, Normalisation), echo/data_processing/generate_embeddings.py, echo/datasets/EchoStudyDataset.py | Replace the pretrained encoders by measured ECG beat windows and frozen long-axis contour features. Reuse actual three-group ECG normalization. Padded study slots follow the precomputed-embedding route. |
| §3.2 and Table 5 | multimodal/models/Multimodal_CLIP.py forward_echo_study, echo/models/EchoViewAggregator.py forward, shared/models/token_aggregation/Pooling.py AttentionPooling | Retain masked valid-mean query attention and study dispatch. Replace the learned view projection with an editable, interpretable physical projection and fix the attention matrices for reproducible scoring. Prose describes 512 to 1024, configs/model/multimodal/model_clip.yaml specifies 512 before pooling. This compact task uses four channels. |
| §3.3 Eq. (1) and reverse loss | multimodal/losses/CLIPLoss.py forward, multimodal/models/Multimodal_CLIP.py training_step | Apply both directions of the actual fixed-temperature loss on held-out projected study pairs. Calibration is unlabeled except for pairing. No stochastic optimization required. |
| §§4.3, 5.2 Table 4 | multimodal/models/Retriever.py _calculate_prediction, phenotype groups and precision/ranks | Cosine retrieval with continuous EDV, ESV, SV and EF discrepancy at rank one in place of thresholded ±0.5 SD precision. |
| §§4.3, 5.1 and §6 | shared/models/linear_probing/LinearProbe.py, ecg/models/DownstreamECGEncoder.py, multimodal/datasets/ECGEchoStudyDataset.py | ECG-only inference retained. Exclude downstream kNN classification, real patient data, clinical diagnostic claims and beat-to-video synchronization. The paper pairs studies within seven days and splits by patient. Here calibration and held-out synthetic subjects are disjoint. |

This is a deterministic engineering adaptation of study alignment. Electrical timing correlations, ellipsoid geometry, artifact models and acceptance limits are benchmark assumptions. They do not estimate clinical performance or reproduce checkpoint training.

## Mechanical source comparison

Run `python3 trace.py` here. It parses upstream files in memory without importing them, removes the selected definition's documentation string on both sides and compares syntax trees without source locations. The four matches are recorded in `evidence/trace.log`. This covers the complete ECG normalizer, full masked attention class, full bidirectional contrastive loss and original view aggregator forward method. The constructor, projection interface, data generator, scoring adapter and calibration implementation are benchmark additions. The private LICENSE is a verbatim copy of the repository notice.
