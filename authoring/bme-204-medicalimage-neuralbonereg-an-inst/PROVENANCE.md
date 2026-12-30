# Stage 0 source audit

Luohong Wu, Matthias Seibold, Nicola A. Cavalcanti, Yunke Ao, Roman Flepp, Aidana Massalimova, Lilian Calvet, and Philipp Fürnstahl. “NeuralBoneReg: An instance-specific label-free point cloud-based method for multi-modal bone surface registration.” *Medical Image Analysis* 112 (2026), 104133. [DOI 10.1016/j.media.2026.104133](https://doi.org/10.1016/j.media.2026.104133).

The local paper.pdf and paper.txt point to the prefetched journal article. The seed gives https://arxiv.org/pdf/2511.14286.pdf as paper_url. The article directs readers to https://neuralbonereg.github.io/ for its code and data (p. 3, footnote 1).

The read-only upstream-repo origin is https://github.com/renlanghuang/castv2 at verified HEAD `48cd7f0ae4b8b34a7601fdb90df01c0febad17cc`. Both match the seed. Its README.md identifies a different paper, “CASTv2: Consistency-Aware Spot-Guided Transformer for Accurate and Versatile Point Cloud Registration.”

## Paper to source mapping

| Paper location | Evidence in the pinned tree |
| --- | --- |
| §3.1, Eqs. (1)–(8) | A complete CT surface and a partial intraoperative cloud share a scale for rigid alignment. Generic operations overlap with models/utils.py (grid_subsample_gpu, apply_transform) and models/models/cast.py (preprocess). These do not supply the paper's instance-specific field or solver. |
| §3.2.1 and Fig. 1 | Missing. No implementation learns and freezes a continuous unsigned distance field from the preoperative cloud. The backbone in models/models/cast.py uses models/kpconv/backbone.py for features on both clouds. |
| §3.2.2, Eqs. (9)–(10), Fig. 1 and §4.2 | Missing. No instance-specific shared MLP with normalized quaternion and translation heads, sparse-to-dense top-K UDF scoring or joint mean distance optimization. The paper uses 5,000 heads, 32 sparse points, 64 retained heads and 3,000 dense points. |
| §4.3, footnote 6 (paper.txt lines 754–764), Tables 2–4 | Direct match to the CASTv2 comparison arm. models/models/cast.py lines 33–48 and 180–219 use learned correspondences, consistency filtering and weighted SVD twice. models/cast/correspondence.py implements the matching stages. The tables report CASTv2 and Ours separately. |
| §4.4, Eqs. (11)–(12) | engine/evaluator.py lines 39–42 compute the same trace-angle and Euclidean translation errors. These metrics are shared across registration methods. |
| §§4.1, 4.3–4.5, 6 | The paper tests CT–ultrasound lower leg and hip and CT–RGB-D lumbar pairs under randomized poses and added noise. Recall requires both rotation below 5 degrees and translation below 4 mm. These are evaluation criteria for ex-vivo data. Restricted exposure and real-time use remain limitations. The supplied data loaders cover indoor scenes and driving datasets. |

## Decision

SKIP_NON_FIT under the missing core source criterion. The pinned project has a functioning registration architecture for a cited baseline. Inspection of the model path and a search across all 37 tracked Python files found neither required module. Reusing geometric utilities or evaluation metrics would leave both central mechanisms to be authored from scratch. No runtime or memory infeasibility is asserted. No replacement repository was substituted.
