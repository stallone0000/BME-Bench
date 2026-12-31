# Grounding (private)

Zhiling Yan, Sifan Song, Dingjie Song, Yiwei Li, Rong Zhou, Weixiang Sun, Zhennong Chen, Sekeun Kim, Hui Ren, Tianming Liu, Quanzheng Li, Xiang Li, Lifang He and Lichao Sun. “SAMed-2: Selective Memory Enhanced Medical Segment Anything Model.” MICCAI 2025. Read the prefetched full text of [arXiv 2507.03698v1](https://arxiv.org/pdf/2507.03698v1.pdf), 4 July 2025, 11 pp. No DOI supplied. [Official code](https://github.com/zhilingyan/medical-sam-bench) at 6938fa39cee9a43b43da9d771b00388209f558cf (verified HEAD). Apache 2.0, retained LICENSE and corporate notices.

|Paper|Repository path and mechanism|Benchmark scope|
|---|---|---|
|§3.1, Fig 1|sam2/function.py validation_step 90–194, sam2/modeling/memory_encoder.py and memory_attention.py|Keep query → read → conditional segmentation → encode/write order. Analytic cine features, radial segmentation and propagated contour tokens stand in for trained dense networks.|
|§3.2 (1)–(2)|sam2/modeling/backbones/hieradet.py 36–79 TemporalAdapter and MultiScaleBlock.forward around 232|adapter.py retains LN, down, 3D conv, GELU, up and residual with fixed weights and causal frame pair. No Hiera attention training.|
|§3.3 (3)–(5)|sam2/modeling/sam2_utils.py 92–146 select_memory_by_similarity_and_iou and sam2/function.py 111–126|bank.py retains flattened cosine (upstream clamps negative), sigmoid confidence, paired feature/position gather. One query, variable K, stable order and solver reranking. Conditional fusion is a solver responsibility in place of learned attention.|
|§3.3 (6)–(7)|sam2/modeling/sam2_utils.py 149–195 update_memory_bank, sam2/function.py 152–187|bank.py retains normalized mask similarity, confidence comparison and paired eviction/append. Float32, bounded warm start and editable eviction priorities for streaming adaptation.|
|§4.1–4.5, Tables 1–5, Figs 2–4|sam2/dataset.py, main.py 101–117 and sam2/function.py validation_step|Paper preserves cine/slice order, filters empty masks, evaluates DSC on 21 internal and 10 external tasks, ablates confidence, temporal context, memory sizes and retrieval, and studies expert CMR annotation time. Here a prompted cardiac short-axis phantom tests overlap, surface, area and motion under scanner and patient shifts. No clinical safety guarantees are stated by the paper. Nesting and geometry constraints are benchmark-specific.|

This isolates runnable core operators. Full H100 pretraining, the pretrained 640-entry pickle, foundation weights, CUDA extension, patient data and the paper's reported clinical scores are outside scope. No checkpoint download.

## Repair review

Rechecked the full 11-page local text and the read-only checkout at the SHA above. The paper's reported results apply to the trained system. The task uses the inference operators in a bounded, prompted cardiac sequence. The phase-aware contour prior, robust profile fit, geometric projection and acceptance thresholds are engineering choices for this benchmark. The upstream read, comparison, replacement and temporal convolution still run in the fixed modules. The repair changes no upstream excerpt or patient data.
