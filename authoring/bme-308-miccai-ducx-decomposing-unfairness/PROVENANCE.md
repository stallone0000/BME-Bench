# Source record

Zikang Xu, Ruinan Jin and Xiaoxiao Li (2026). “DUCX: Decomposing Unfairness in Tool-Using Medical Chest X-ray Agents.” MICCAI 2026 per seed. The local full text is arXiv:2603.00777v2, 24 May 2026, https://arxiv.org/pdf/2603.00777v2.pdf. The seed and CITATION.cff omit “Medical” in the title. No DOI supplied. Venue comes from the benchmark catalog, not a proceedings claim from the PDF.

https://github.com/nanboy-ronan/duck at 311c0d3087afae7f2cab2afdf1e560c923d1142e (checked local HEAD). The three local symlinks refer to the prefetched files. No clinical data copied.

## Crosswalk

* §§2.1–2.2, Fig. 1, Eq. (1). medrax/agent/agent.py process_request and execute_tools, launch_over_chexbench.py serialize_messages, analysis/fairness_posthoc.py parse_trace and run_single lines 1035–1125. The audit assumes access to logged calls, observations and final responses. Use this downstream boundary. The launchers, trained tools and external judge are outside the offline audit.
* §2.3 and Table 1. analysis/compute_fairness_metrics.py compute_fairness_metrics lines 50–178 and bootstrap_metrics. Retain correctness and binary subgroup accuracy comparisons. The study does not prescribe diagnostic safety cutoffs and flags base-rate sensitivity of DP.
* §2.3 Eq. (2), Fig. 2. analysis/fairness_posthoc.py run_single records tool presence, lines 2122–2202 also compute adjusted uplift. analysis/generate_paper_figures.py build_figure2_data lines 83–108 uses accuracy_when_tool_present. Use conditional accuracy as in the equation, with signed contrasts.
* §2.3 Eqs. (3–4), Fig. 3. analysis/fairness_posthoc.py lines 629–652, 741–796 and 2022–2063. Preserve START, repeated calls and direction. The released table divides by total group transitions. Use source-row conditioning per Eq. (3).
* §2.3 Eq. (5), Table 2. analysis/fairness_posthoc.py HEDGE_PATTERNS and DEMOGRAPHIC_PATTERNS, strip_think, count_patterns, extract_text_fragments, run_single lines 1089–1100 and 2330–2410. Use the two deterministic lexical gaps. Optional score_reasoning_with_deepseek excluded.
* §§2.4, 3–4. Two cohorts, five drivers, six-choice QA, five questions per study in the curated cohort, age threshold 60 and gender contrasts, 1000 bootstrap replicates for published CIs. Changes in tool exposure, repeat grounding, segmentation and visualization disparities, and synthesis styles motivate shifts. No attempt to replicate absolute paper scores or confidence intervals.

## Engineering extension

Replace run_single's exact q_to_case join by uncertain linkage of two de-identified exports of synthetic chest projections. The image corruption, calibration data and within-batch bijection are benchmark extensions. Preserve study clustering across five questions. Carry fractional evidence through outcome, tool-conditioned accuracy, routing and response disparities. This tests metadata linkage error propagation into a clinical informatics audit. No patient advice, intervention or causal attribution. Only independent analysis code is extracted. The root NOTICE concerns the separate MedRAX agent components, none vendored. Include the unchanged Apache 2.0 LICENSE and identify modifications in the extracts.

## Extract manifest

* environment/trajectory.py consists of analysis/fairness_posthoc.py lines 39–49, 65–74, 113–120, 395–407, 417–472, 524–530, 629–652, 962–986. Dataset-specific names and comments have been neutralized. question_features is the study-level adaptation of run_single's tool path, lexical counts and Counter transition loop. It runs on the actual simulated messages before either implementation sees them. The verifier caches identical serialized traces.
* environment/fairness_posthoc.py is the editable analysis boundary. It adapts the former run_single join and the correctness comparison from compute_fairness_metrics to both candidate indices. The supplied implementation extends that file with the fractional join and weighted group computations. Rare exposure cells receive 0.5 successes and 0.5 failures, and outgoing edges receive 0.25 each, per group and batch. These stabilizers and the linkage losses are benchmark additions.
* No weights, example questions, figures, agent components or notebook outputs were copied. The paper and upstream repository remain private links.
