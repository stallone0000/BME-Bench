# Stage 0 grounding

Nora Schneider, Georg Manten and Niki Kilbertus. “Conservative Continuous-Time Treatment Optimization.” 40th Conference on Neural Information Processing Systems (NeurIPS 2026). [arXiv:2603.16789v2, 9 November 2026](https://arxiv.org/pdf/2603.16789v2.pdf). No DOI supplied. The local PDF and text are symlinks to the prefetched files.

## Source identity

- Paper p. 7, footnote 3 links [NoraSchneider/SigCTO](https://github.com/NoraSchneider/SigCTO). The separate inspection clone in `official-repo/` has HEAD `6a2e7830e60adbd832e974e468174f765384e25a`. The only advertised branch is main, with no tags. Its entire tracked tree is `README.md`, which says “Code coming soon”.
- The seed's read-only `upstream-repo/` links to [samholt/ode-discovery-for-longitudinal-heterogeneous-treatment-effects-inference](https://github.com/samholt/ode-discovery-for-longitudinal-heterogeneous-treatment-effects-inference), verified HEAD `8975ffa2a362357d0d938e7243fa0b47b623a926`. Its README identifies the ICLR 2024 paper “ODE Discovery for Longitudinal Heterogeneous Treatment Effects Inference”.

## Paper to source audit

| Paper location | Source correspondence |
|---|---|
| §§3–4.1, Eqs. (1)–(3) | Open-loop control with running and terminal costs under controlled stochastic dynamics. The seed's `libs_m/ct/src/models/sindy.py` concerns individualized ODE response prediction, a baseline in §§5.2 and I. No official implementation available. |
| §§4.2–4.3, Eq. (4), App. E.3 | The accumulated discrepancy between conditional path distributions uses signature kernels, observed and predicted snippets, and regularized conditional embeddings. No implementation in either checkout. |
| App. F, Algorithm 1, App. H | Precomputation and repeated evaluation at predicted boundary states during optimization of treatment timing and doses are missing from both trees. |
| §5.1, App. G.1, Eqs. (12)–(16) | The seed's `libs_m/ct/src/data/cancer_sim/cancer_simulation.py` contains related discrete tumor growth, drug decay and radiation terms in `simulate_factual` and counterfactual routines. This is partial physical overlap. It does not implement the paper's conservative optimization for terminal volume or 70% reduction with treatment intensity penalties. |
| §§5–6, Apps. G, I and K | The paper evaluates simulator costs for cancer and COVID-19, offline prediction and mismatch on ICU histories, and sensitivity to partial observation, confounding and noise. The seed's `run.py` runs a separate prediction study. |

The official repository meets the mandatory README-only exclusion. No task or substitute implementation was produced.
