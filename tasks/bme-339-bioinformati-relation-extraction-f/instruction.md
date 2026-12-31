# Repair a dietary evidence graph

A literature review team has five exports of sentence-level relations for the same diet, phenotype and biomarker mentions. Some adapters use different label conventions. An explicit report of no effect can look like incidental co-mention, and an apparent increase can reflect a reversed contrast. A few sentences have been adjudicated. The review team needs faithful article summaries and signed evidence across studies.

Implement `postprocess_relations` in `/workspace/pipeline.py`. Return one corrected reading per sentence pair. The existing pipeline resolves identifier bridges before your function runs and builds the graph from your readings afterwards. You can add local Python modules. Keep `evidence.py` unchanged.

Read `/workspace/CONTRACT.md` for the data, invariants, score definitions and all acceptance limits. Run `python3 smoke.py` in `/workspace` to check the interface. Work offline on CPU. The evidence is simulated for method evaluation. The graph describes claims in articles and must not be interpreted as clinical advice.
