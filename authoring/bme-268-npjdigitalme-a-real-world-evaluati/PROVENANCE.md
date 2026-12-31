# Private Stage 0 record

Oliver Normand, Esther Borsi, Mitch Fruin, Lauren E Walker, Jamie Heagerty, Chris C. Holmes, Anthony J Avery, Iain E Buchan, and Harry Coppock. “A real-world evaluation of LLM medication safety reviews in NHS primary care.” *npj Digital Medicine* (2026). [DOI 10.1038/s41746-026-03457-w](https://doi.org/10.1038/s41746-026-03457-w). Publication metadata follows the seed. Section and equation numbering below follows the supplied 46-page [arXiv:2512.21127v1](https://arxiv.org/pdf/2512.21127.pdf) dated December 2025, read from paper.txt.

The paper's Code Availability section names https://github.com/i-dot-ai/medguard-paper. Verified the local origin and HEAD `1f57b7dc8362db3a8144273b0d2714fe7dfc7cef` against the seed. The PDF, text, and repository are symlinks to the prefetched originals.

## Paper to source mapping

Paths below use P for `medguard-preprocessing/src/medguard/` and E for `medguard-evaluation/medguard/`.

| Paper location | Upstream source | Function and scope |
| --- | --- | --- |
| §§2.1–2.2, G.2–G.3 | P `data_processor.py` (build_patient_profiles_from_ids, build_patient_profiles), `models.py` | Linked coded EHR events, prescriptions, observations and hospital history become longitudinal patient profiles and chronological prompts. |
| §2.4, Appendix B.1–B.3 | P `data_processor.py` (get_patients_by_filters), `sql/filters/*.sql`, E `analysis/secondary/expert_pincer_comparison.py` | Temporal cohort selection with start and duration constraints. For example, 033 tests overlapping prescriptions and an INR monitoring window. The paper uses a 14-day persistence criterion after Jan 1, 2020 and excludes 016 and 043 from validated indicator analyses. |
| §2.3, Appendices A and G.3 | E `agents/reasoning_agent/prompt.py`, `agents/reasoning_agent/workflow.py`, `scorer/models.py` | A single model generation with a response schema produces an intervention flag, probability, issues, evidence and proposed action. The prompt requires current evidence and specific actionable recommendations. |
| §§2.5–2.8, 3.1–3.3, Appendices E, H and F.1 Eqs. (1)–(5) | E `app/backend/main.py`, `evaluation/clinician/models.py`, `analysis/failure_mode_analysis.py`, `analysis/complexity_correlation.py` | Clinician review gates detection, complete issue identification and appropriate intervention. The separate composite combines issue precision and categorical recall via F1, then averages with graded intervention credit when issue F1 is defined. The failure review includes uncertainty, patient context, practice, factual errors and unsafe sequencing. |
| §2.9, Appendix F.2 Eqs. (6)–(12) | `medguard-evaluation/evals/eval_reasoning_ground_truth.py`, E `ground_truth/main.py`, `scorer/ground_truth/scorer.py` | Model synthesis of clinician feedback followed by semantic matching. calculate_f1_score uses precision and unique matched reference IDs for recall. llm_as_a_judge awards 1 for true negatives, 0 for flag disagreements and mean issue/intervention F1 for joint positives. |
| §§2.9.1–2.9.3, 3.4 and Appendix C | E `analysis/model_comparison.py`, `analysis/secondary/self_consistency.py`, `analysis/secondary/performance_by_ethnicity.py`, `analysis/secondary/population_level_metrics.py` | Six configurations with ten repeats, conditional re-flagging, three counterfactual ethnicity variants with three epochs, and population reweighting of the random indicator-negative subset. |

## Fit decision

The review agent calls `get_model().generate`. The primary study uses gpt-oss-120b, with two H100s available for local serving (G.1). Even the 20B comparison model at four bits per parameter would occupy approximately 20 billion × 0.5 / 2^30 = 9.31 GiB before runtime state. This is a weight estimate, not a measured run. No study weights or patient input directory are supplied. The repository README documents the access restriction. The ground-truth evaluation loads a missing profile JSONL and requires model judgement for positive cases.

The study retained 277 of 300 sampled cases. It reports 95.7% binary accuracy but only 130/277 fully correct reviews. Appendix D explains why coded changes cannot stand in for clinician judgements. In B.3, the clinician rejected the specific indicator in 22/73 cases and found other issues in 20 of those 22. Synthetic profiles could exercise the SQL, but using those flags as truth would remove the contextual review and intervention assessment being studied. Replaying match labels would retain only score arithmetic. Stage 0 therefore ends with SKIP_NON_FIT, before task creation or Docker runs.
