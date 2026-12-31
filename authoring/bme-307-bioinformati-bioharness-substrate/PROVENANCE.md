# Private Stage 0 provenance

Meng Xiao, Chuan Qin, Jinmiao Chen, Yihang Cheng, Yuanchun Zhou and Hengshu Zhu (2026). “BioHarness: Substrate-Aware Evidence Assembly for Biomedical Question Answering across Literature, Knowledge Bases, and Biological Atlases.” *Bioinformatics*. DOI [10.1093/bioinformatics/btag795](https://doi.org/10.1093/bioinformatics/btag795). Venue and DOI follow the seed. The supplied [full text](https://arxiv.org/pdf/2606.19396.pdf) is arXiv:2606.19396v1, 17 June 2026, with a placeholder journal header dated 2022. Page numbers below follow this 14-page version.

Seed repository [coco11563/bioharness_eval_framework](https://github.com/coco11563/bioharness_eval_framework), HEAD verified as `6b4c944b0f7e2189bb88a5284a5c53e72f6da71e`. Local links point to the prefetched PDF, text and unmodified checkout.

## Paper to checkout

Source paths below are relative to `src/framework_eval/` unless marked as repository root.

| Paper | Source and scope |
|---|---|
| Literature Evidence Assembly, pp. 2–3, Figs. 2–3, Algorithm 1 line 1 | `extensions/methods/rag_qdrant.py` implements a baseline query, retrieval, reranking and context construction via external services. It lacks the full hypothetical-abstract and original-query merge used by the paper. |
| Grounded Evidence Sufficiency Control, pp. 3–4, Algorithm 1 lines 2–11, thresholds p. 6, Fig. 8 | `extensions/methods/oai_chat.py` extracts first-token log probabilities. There is no controller combining the proxy c = exp(ℓ), format-dependent grounding and empty-answer checks to return a draft or escalate (θg = 0.5, θc = 0.7). |
| Structured Biomedical Evidence Substrates and Executable Evidence Repair, pp. 4–5, Algorithm 2 lines 1–18, Figs. 9–10 | No implementation of alias resolution, read-only atlas routing and fetch, or bounded generate/execute/observe trace. Root `docs/snapshot-provenance.md` describes external runs. The AGTIL alias lookup and FDXR tissue filter NX ≥ 1.0 are paper case studies. Stored expression scores cannot perform those operations on new measurements. |
| Task-constrained Answer Generation, p. 5 | `methods/no_context_llm.py` and `extensions/methods/oai_chat.py` build prompts. `eval/extraction.py` handles output parsing. The trace-to-evidence-pack generator is absent. |
| Experimental Settings, pp. 5–6, Table 1 and Figs. 5–7 | `eval/evaluator.py`, `eval/scoring.py`, `eval/factoid_token_f1.py` and `eval/continuous_v2.py` cover evaluation and aggregation. The paper reports 100 × mean item score over each dataset or all 19,302 items across eight datasets, using exact match, set F1, token F1 or ROUGE-L by format. The checkout's revised snapshot pools 21,752 scored items over nine datasets with LitQA2 separate. Root `verify.py` recomputes factoid token F1 and uses saved scores for other formats under continuous-v2. It does not execute the routing ablations, latency trials or backbone sweep. |

The paper evaluates QA accuracy and inference cost. It specifies read-only structured access and a bounded repair loop, with no patient-level intervention or clinical safety limits.

## Gate decision

SKIP_NON_FIT for missing core source. The paper's first-page footnotes distinguish BioHarness_Chi from the evaluation scripts. Root `README.md` lines 53–76 identify the companion BioHarness repository's `paper_reproduction/` as the research implementation. Root `verify.py` lines 1–24 explicitly describe snapshot verification and an instruction-only live mode. Replacing the missing engine with new synthetic routing logic would leave the supplied upstream code responsible for scoring or generic service calls alone. No task build or controls were run.
