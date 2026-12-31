# Private grounding

Kristoffer Moos, Anne Ivalu Sander Holm, Yoel Perez Haas, Roman Ludwig, Jesper Grau Eriksen and Stine Sofia Korreman. “Modeling bilateral lymphatic head and neck tumor progression for personalized elective target volume definition.” Physics in Medicine & Biology (2026), DOI 10.1088/1361-6560/ae36e2. Publication metadata from the seed. The linked full text is the 26 September 2025 preprint (British spelling), https://arxiv.org/pdf/2509.24911.pdf, 172 pages. Section and equation numbers below refer to that version.

Section 3 footnote 1 points to https://github.com/lycosystem/lymph at which the supplied checkout resolves to 14f85757f5fbbcd8fdcf7c46496a6f0a9d5c39b4. Paths below are relative to src/lymph. The distribution carries the verbatim MIT license in tests/NOTICE outside the blind workspace.

| Paper | Upstream implementation | Benchmark use |
|---|---|---|
| §§2, 3.1, Fig 2, (1)–(2) | graph.py AbstractNode, Tumor, LymphNodeLevel.comp_bayes_net_prob, Edge.transition_tensor, Representation state enumeration, utils.py comp_transition_tensor, models/unilateral.py 653–661 and models/bilateral.py 443–446 | Binary slice, known primary, fixed chain construction, 16 states per side and their outer product. The paper stratifies by stage. The task takes side-specific parameters directly. |
| §3.1 (3)–(4), §3.3.1 (7) | modalities.py Modality.confusion_matrix, graph.py comp_obs_prob, models/bilateral.py 619–629 | Replace homogeneous observation encoding with incomplete, level-dependent dual observations. Normalize within each paired parameter draw. |
| §3.2 (5)–(6), §3.2.1, Apps A–B | models/unilateral.py and models/bilateral.py likelihood, tests/emcee_integration_test.py | No refit of 428 patients or reproduction of the 1.5M samples. The 14 parameters per draw match the paper’s parameterization. The independent verifier uses synthetic logit perturbations with a shared draw effect and two varying calibrations. Table 3 and the paper’s 0.71 sensitivity and 0.90 specificity are context only. |
| §§3.3.2–4 (8)–(13) | models/bilateral.py posterior_state_dist, marginalize and risk, matrix.py compute_encoding | All complements of field masks, including single omissions, evaluated per draw. Upper credible endpoint controls any miss. The decision rule is a benchmark extension of the paper’s descending marginal inclusion policy. |
| §§4.1–4.4, Apps C–P, §§5.3–4 | tests/binary_bilateral_test.py and models/bilateral.py provide paired diagnosis and risk primitives only | The paper compares N0, ipsi II, ipsi II+III and bilateral II under thresholds of 2–20%. The verifier draws synthetic states and paired scans for untreated primaries, varying side asymmetry, missingness, discordance and level-specific sensitivity. It sets case-specific risk limits. |

The nonnegative inverse planning problem, setup perturbations, synthetic sector response matrices, organ endpoints and numerical limits are benchmark inventions. Neither the article nor the package supplies a dose engine or validates these endpoints clinically. No patient data, clinical recommendations, post-treatment extrapolation or claims of prospective safety.

## Round 1 additions

The graph, modalities and immutable model prefixes are unchanged. Single omissions in the joint risk table give the marginal probabilities used in the new burden loss. The two-compartment projection model, motion-registered setup envelopes, common spared volume, functional weighting and dose-deficit loss are synthetic extensions. No inference of patient-specific clinical thresholds or validation of a tracer protocol is intended.
