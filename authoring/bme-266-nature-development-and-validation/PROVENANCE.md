# Private Stage 0 record

Dyke Ferber et al. “Development and validation of an autonomous artificial intelligence agent for clinical decision-making in oncology.” *Nature Cancer* **6**, 1337–1349 (2025). [DOI 10.1038/s43018-025-00991-6](https://doi.org/10.1038/s43018-025-00991-6). Citation from the pinned README, which specifies Nature Cancer where the seed says Nature and leaves the DOI blank.

Repository [dyke-f/llm_rag_agent](https://github.com/dyke-f/llm_rag_agent), verified HEAD `05fd9df8a9af59b87b8c2ffbd206662299dfb142`.

The linked full text is Ferber et al., “Autonomous Artificial Intelligence Agents for Clinical Decision Making in Oncology,” [arXiv:2404.04667v1](https://arxiv.org/abs/2404.04667v1), 6 April 2024. The mapping below references this version. Its eleven cases differ from the twenty reported for the publication in the repository README.

## Paper to checkout mapping

Line ranges refer to paper.txt. Source paths are relative to RAGent/DSPY/. The paper specifies a tool loop and Algorithm 1, with no numbered physical equations.

| Section and lines | Operator and implementation |
|---|---|
| Main text and Fig. 1 workflow, 105–142. Methods, Agent composition, Tools, 366–401. Model Specifications, 428–436 | Patient context and query drive iterative tool selection and reuse of outputs. med_agent.py:538–603 dispatches model-selected calls. Lines 67 and 713–724 configure GPT-4 and require a function-calling OpenAI client. The return at line 592 precedes the inline retrieval call. |
| Tools, 372–401 | agent_tools.py:84–158 uses hosted vision inference. Lines 216–268 delegate biomarker prediction to absent Histology modules. Lines 358–460 resize the image, rescale boxes and union masks from an absent MedSAM implementation with a placeholder checkpoint. The paper's longitudinal area ratio links segmentation to calculate at line 200. |
| Dataset composition and Embedding creation and indexing, 300–365 | filter_data_sources.py, deduplicate_data.py, preprocess_sources.py and embed.py prepare the index. rag_config.py:35–45 and chroma_db_retriever.py:151 onward cover chunking and vector search. The preprint uses 128/256/512-token segments with 50-token overlap and 3,072-dimensional hosted embeddings. |
| Combine, retrieve and generate responses, 403–424. Supplementary Table 2, Algorithm 1, 1141–1201 | rag.py:254–330 generates searches, retrieves, reranks, deduplicates and constructs references. Algorithm 1 specifies 10–14 queries, 40 hits and 10 retained per query, while the prose says up to twelve queries. rag.py:350 onward, signatures.py and citations_utils.py implement strategy, response generation and optional citation checks. The notebook configures DSPy with OpenAI. |
| Clinical Case Generation and Human results evaluation, 438–492. Supplementary Tables 1 and 3–7 | patient_cases.py and run_experiment.ipynb cover inputs and execution. Four clinicians assessed tool use, completeness, helpfulness, statement correctness including potential harm, and citation support with adverse tie resolution. Automated citation checks do not reproduce that adjudication. |

## Gate decision

Skip. The repository supplies orchestration but no offline reasoning engine. Neither the imported RAGent/Tools tree nor specialist checkpoints are in the checkout. Synthetic patient inputs cannot replace those implementations. Replaying dummy tool responses would remove the core inference under evaluation. No Docker benchmark or resource measurements were attempted.
