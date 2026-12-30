# Private Stage 0 record

Difei Gu, Yunhe Gao, Yang Zhou, Mu Zhou, and Dimitris Metaxas. “RadAlign: Advancing Radiology Report Generation with Vision-Language Concept Alignment.” International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI), Springer, 2025, pp. 484–494. The proceedings details follow the repository citation and the seed. The seed supplies no DOI.

[Full text, arXiv:2501.07525v2, 22 July 2025](https://arxiv.org/pdf/2501.07525v2.pdf) · [Official repository](https://github.com/difeigu/radalign) · verified HEAD `7e5432844d984a529bec2b8f39f14bf64e2eb35b`.

Read the linked 11-page paper in full via `paper.txt`. All paths below are relative to the read-only linked checkout.

## Paper and implementation

| Paper | Source and correspondence |
| --- | --- |
| §3.1, Fig. 1 | `src/health_multimodal/concept_model.py:232–305,422–438` contains the resulting 14 criteria and class-to-description indices for normal and five findings. The model consumes these fixed lists. The initial LLM mining step is described in the paper. |
| §3.2, Eq. (1) | `Concept_VLP` in that file, lines 34–40, 551–561, 629–642 and 664–678. Text features are normalized projected description embeddings. Learned queries attend to flattened projected image patches through 16 heads. See also `src/health_multimodal/image/model/pretrained.py:55–65,87` and `src/health_multimodal/text/utils.py:28–29` for external encoder initialization. |
| §3.2, Eq. (2) | `src/health_multimodal/concept_model.py:646–652` computes per-criterion dot products. The paper uses temperature-scaled negative log softmax for a positive description. The active `ClipInfoCELoss` in `src/health_multimodal/loss.py:28–65` instead sums sigmoid binary cross-entropies against any matching positive class. Temperature division is commented out. |
| §3.3, Eqs. (3)–(4) | `src/health_multimodal/concept_model.py:561–568,653–661` concatenates 65 description scores for a five-output linear head. `src/trainer_concept.py:303–320` drops the normal label, uses positive-weighted binary classification losses for classes with positives, then adds the summed alignment loss. The paper specifies classification cross-entropy plus the mean over criteria. |
| §3.4, Eqs. (5)–(6) | `src/caption_gen_querying_token.py:42–160,189–275` stores keyed image tokens, ranks by cosine similarity of flattened tokens, looks up report text and passes examples to the generator. `src/caption_gen_querying_token_openi.py` carries the external evaluation path. `src/token_retrieval_topk.py:56–175` contains parallel retrieval helpers. |
| §§3.3–3.4, Fig. 1 | `src/chat_bot.py:70–133,232–372` thresholds predictions, derives findings from the description mapping and builds a prompt with retrieved examples. The clinical objective is to reduce unsupported or omitted findings while preserving the predicted diagnostic content during rewriting. No numerical patient safety guarantee is stated. |
| §§4.1–4.2, Tables 1–2, Fig. 2 | MIMIC-CXR and external IU X-ray/OpenI. F1 and AUC cover atelectasis, cardiomegaly, consolidation, edema and pleural effusion. See `src/get_cls_threshold.py`, `src/get_cls_threshold_openi.py` and `src/health_multimodal/concept_validation.py` for thresholds and AUC. The paper evaluates report factuality with GREEN. `src/plot_results.py` plots recorded GREEN values. `src/feature_token_heatmap_weight_cross.py:get_heatmap` inspects attention. Ablations favor 14 criteria and seven retrieved reports, reflected in `src/caption_gen_querying_token.py:30–37` and `downstream_config_mimicbest.yaml:13`. |

## Offline feasibility

The checkout contains real model code. Its inference entry point constructs the pretrained encoders and loads a separately trained alignment checkpoint. Neither this checkpoint nor an aligned case bank or paired radiograph/report corpus is shipped. Both MIMIC and OpenI configurations point to external files. Rebuilding the bank requires the learned model and paired cases. The paper's training procedure uses 40 epochs on MIMIC-CXR with a fixed text encoder. A phantom could supply images but cannot supply the missing learned image-to-language mapping. Providing invented aligned tokens would bypass the key visual inference step and leave a generic similarity search.

The default report path calls a hosted model in `src/chat_bot.py:119–129,372`. The separate local prompt runner in `src/chat_bot_llama.py:19–26` requests an 8B model in bfloat16 on CUDA. At two bytes per parameter, roughly 16 billion bytes (14.9 GiB) are required before activations, exceeding both the 2 GiB GPU and 3 GiB combined limits. This is a static lower-bound estimate. No model was downloaded or benchmarked. Stage 0 stopped before task construction.
