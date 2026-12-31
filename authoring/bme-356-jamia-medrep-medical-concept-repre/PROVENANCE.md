# Private source record

Junmo Kim, Namkyeong Lee, Jiwon Kim, Kwangsoo Kim. MedRep: medical concept representations for general electronic health record foundation models. Journal of the American Medical Informatics Association (JAMIA), 2026. DOI 10.1093/jamia/ocag032. Seed journal citation. Local full text is the 18-page preprint arXiv:2504.08329v3 dated 14 August 2025, https://arxiv.org/pdf/2504.08329.pdf. The preprint uses unnumbered equations.

Official https://github.com/kicarussays/medrep at 92a813a52f5b1c2c96022e3d6cc48928a3d65d20 (checked against git HEAD). The three resource links in this directory point into the prefetch cache. The upstream checkout remains read-only.

| Paper location | Implementation under codes/ | Boundary here |
|---|---|---|
| Introduction, Fig 1, Results “Data and target outcomes”, Table 1 | preprocessing/create_trajectory.py, labeling.py, phenotypes.py, tokenize_for_finetune.py | Internal vs external vocabulary transfer. No real patient records or outcome fitting. |
| Methods “Concept curation”, supplement 4 | representation/preprocess_for_representation.py, representation/gnn_representation.py edge construction | Four domains, ten ordinal assay bins, untyped graph. Bound degree by construction. |
| Methods “Prompt design for generating descriptions”, supplement 5, MLM | representation/gpt_description.py, description_tokenize.py, description_representation_1.py and _2.py | Begin at frozen text feature interface. Simulate related descriptions with shared clinical, family and variant factors. No network inference. |
| Fig 2, Methods “MedRep: Medical concept representation learning”, G=(C,E), X, A, g, U,V, projected cosine critic, log positive over intra/inter negatives, symmetric LG, softmax KL(text ‖ graph) | src/graph_model.py Encoder, Model.projection/sim/semi_loss/loss/kl_loss, drop_feature. representation/gnn_representation.py alternating optimizer steps. configs/grace.yaml and supplement 6 | Live two-layer encoder and both losses. Tiny full graphs replace 30/20/10 neighbor batches. CPU native tensor convolution, residual self weighting and deterministic short adaptation. |
| Methods “Trajectory construction”, Fig 1, Discussion future retrieval tools | src/embeddings.py EhrEmbeddings.forward, representation/select_representation.py, src/trainer.py external concept lookup | Live frozen concept plus visit/day/domain/age composition and normalization. Extend exact indexing to uncertain external crosswalk. |
| Methods “Pretraining and finetuning details”, “Outcome labeling”, “Qualitative analysis”, Figs 3–5, Tables 2–3 | experiments/pretrain.py, finetune.py, medgemma.py, src/baseline_models.py | Paper evaluates internal holdout and external fixed transfer, three seeds, AUROC/AUPRC, graph and forgetting ablations. Mortality and long stay use admission midnight, readmission discharge midnight, phenotypes second-day midnight, events prior day. No post-cutoff outcome evidence. Here retrospective two-day representation fidelity replaces downstream predictions. |

The source reports no therapeutic safety bound. Dose and decile displacement constraints here are synthetic engineering safeguards. This is an extension of representation learning and lookup, not a replication of published hospital results. Neither released 22.1 GB array, protected clinical data, nor the full foundation model is needed to execute the graph stage. Keep the attached upstream MIT notice with copies in the private distribution bundle, separate from the blind workspace.
MIT License

Copyright (c) 2025 Junmo Kim

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
