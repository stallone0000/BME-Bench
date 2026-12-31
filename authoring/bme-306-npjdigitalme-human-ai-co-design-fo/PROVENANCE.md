# Private Stage 0 review

Jean Feng, Avni Kothari, Patrick Vossler, Andrew Bishara, Lucas Zier, Newton Addo, Aaron Kornblith, Yan Shuo Tan, and Chandan Singh. “Human-AI Co-design for Clinical Prediction Models.” *npj Digital Medicine* (2026). DOI [10.1038/s41746-026-02838-5](https://doi.org/10.1038/s41746-026-02838-5).

The supplied full text is [arXiv:2601.09072v1](https://arxiv.org/pdf/2601.09072v1.pdf), 14 January 2026. Section and table references below refer to this version. The seed supplies the publication DOI and venue. Section 5.2 identifies the official repository.

- repo_url = https://github.com/jjfenglab/hachi
- head_sha = 4364b3ab91db09fb25c7ae62238a72bc48598dd5 (verified against local Git HEAD)
- Local symlinks point to the prefetched PDF, text and read-only source tree.

## Paper and implementation

The paper specifies the search in prose in §2, Fig. 1a and §4.1. It has no numbered optimization equations. Paths beginning with ET/ below are relative to src/ensemble_trainer/.

| Paper location and mechanism | Upstream source at pinned HEAD |
|---|---|
| §4.1 step 1, App. B.1–B.2. Extract keyphrases from notes, split observations, rank terms and initialize k yes/no questions. | src/keyphrase.py:191–219 runs batched prompts. ET/data_operations.py handles partitions. ET/baseline_trainer.py, ET/concept_generator.py:53–107 and ET/greedy_concept_selector.py:113–173,255–287 build and submit the initial proposal. |
| §4.1 step 2, App. B.3. Cycle over positions and propose replacements conditional on the k−1 retained concepts. | ET/greedy_trainer.py:78–182 coordinates the loop. ET/greedy_concept_selector.py:86–112,174–287 scrubs terms, constructs the prompt and calls the model. ET/model_utils.py:21–114 fits a weighted joint regression on rescaled retained features and words and ranks word coefficients by magnitude. ET/concept_generator.py:108–180 routes replacements through the standard generator. |
| §4.1 step 3, App. B.4. Annotate each proposed question for each note and compare candidate models with the incumbent. The appendix allows fractional answers. The study reports lasso logistic models, ten iterations and multiple seeds. | ET/feature_extraction_manager.py:96–97,231–232 calls src/common.py:329–411 for uncached non-tabular questions. ET/selection_operations.py and ET/greedy_concept_selector.py:288–383 compare weighted held-out AUC or accuracy via src/common.py:152–233. The implementation samples among near-ties. |
| §4.2, Fig. 2. Experts review errors, annotations and learned factors and change prompts or statistical constraints across rounds. | ui/build_standalone.py, ui/templates/complete_standalone_template.html, ui/static/complete_standalone.js and the round-specific prompt trees under exp_tbi and exp_aki. Clinical review is external. |
| §§2.1, 4.3, Tables 1, 3, A1–A2. Five pediatric head-injury concepts. Restrict to pre-imaging evidence, remove prior diagnoses and outside CT results, check risk/protective signs and balance sites. Evaluate by campus and compare specificity near sensitivity 0.90. | exp_tbi/sconscript:51–123,202 configures rounds, exp_tbi/prompts/filter_note.txt specifies exclusions, ET/data_operations.py:157–181 carries sample weights and ET/greedy_concept_selector.py:310–355 applies weights and optional sign checks. The study comparisons are reported in the paper. |
| §§2.2, 4.3, Tables 2, 3, A3. Ten preoperative concepts. Refine surgery, medication and patient descriptors and test on a later period. With b the last preoperative serum creatinine, AKI means max within 48 h minus b ≥ 0.3 mg/dL or max within 7 days divided by b ≥ 1.5. | exp_aki/sconscript names preassembled input CSVs and round configurations. exp_aki/prompts/{with_aki,round2,round3}/ contains the descriptor, initialization, replacement and annotation prompts. The clinical measurements and cohort labels are external inputs. No offline creatinine trajectory engine is supplied. |

## Gate decision

Both study configurations select GPT-4o through an API (exp_tbi/sconscript:37–47 and exp_aki/sconscript:34–45). ET/trainer.py initializes clients via src/llm_utils.py:32–84. The experiment files also point to a publication release for reproduction. The supplied checkout has no study completion database or offline inference model. The synthetic demo still uses a model API. Section 5.1 confirms the clinical datasets are unavailable publicly.

Synthetic notes could replace private records, but each new proposal still needs note-conditioned answers. tests/fixtures/mock_llm.py fixes the suggested concepts and draws binary answers with probability 0.3 regardless of note evidence. Precomputing a fixed feature table would bypass the adaptive proposal and annotation mechanism. The remaining logistic fits and selection cannot reproduce the study's core clinical agent offline. Stage 0 therefore stops before task construction or Docker calibration.
