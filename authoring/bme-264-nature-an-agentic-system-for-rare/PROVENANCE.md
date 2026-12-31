# Private Stage 0 evidence

Weike Zhao, Chaoyi Wu, Yanjie Fan, Pengcheng Qiu, Xiaoman Zhang, Yuze Sun, Xiao Zhou, Shuju Zhang, Yu Peng, Yanfeng Wang, Xin Sun, Ya Zhang, Yongguo Yu, Kun Sun and Weidi Xie. “An agentic system for rare disease diagnosis with traceable reasoning.” *Nature* (2026). [DOI 10.1038/s41586-025-10097-9](https://doi.org/10.1038/s41586-025-10097-9).

The seed supplies the journal citation. Section, equation and algorithm numbers below refer to the linked 63-page [arXiv v3 manuscript](https://arxiv.org/pdf/2506.20430v3) dated 16 February 2026, available here as `paper.pdf` and `paper.txt`. Section 10 identifies [the official repository](https://github.com/magic-ai4med/deeprare). Verified checkout HEAD `7897820c2a15a67956f2f73421fb8e57688f5fe5` against the seed.

## Paper and source correspondence

| Manuscript | Operation | Checkout |
| --- | --- | --- |
| §§2.1, 8.1, Eq. (1), §13.1 Algorithm 1 | Phenotype text or HPO terms, optional WES VCF, ranked diseases and evidence-linked rationale. The formulation also allows missing phenotype when genotype is present. | `main.py`, `main_gene.py` select the host and invoke `make_diagnosis` in `diagnosis.py` or `diagnosisGene.py`. |
| §§8.2–8.3, Eqs. (2), (15) | Extract phenotype names and map to HPO by BioLORD cosine matching with manuscript cutoff 0.8. Structured HPO bypasses extraction. | `hpo_extractor.py` functions `extract_phenotypes_from_text`, `map_phenotypes_to_hpo`, `topk_similarity`. |
| Eqs. (3)–(6), (16)–(17), Algorithm 1 lines 11–22 | Web and case evidence, phenotype tool suggestions, memory and provisional diagnosis. Top 50 by embedding cosine, MedCPT reranking and LLM relevance check. | `diagnosis.py:224–314,364`, `utils.py:set_up_data`, `tools/{web_search,page_fetch,pubcase_finder,phenobrain_api,llm_agent}.py`. Both entry points bind OpenAI mini-completions and embeddings even when another host is selected. |
| Eqs. (7)–(10), §13.10 Listing 1 | GRCh37 variant effect, frequency, pathogenicity and inheritance filters, OMIM and HiPhive prioritization, followed by LLM synthesis. | `diagnosisGene.py:448–465` invokes `tools/exomizer_inference.py:ExomiserRunner` after phenotype reflection in this checkout. The wrapper configures and launches Java, parses results and prompts the host. `tools/exomizer_split.py` also shells out. |
| Eqs. (11)–(14), Algorithm 1 lines 32–46, §13.3 | Normalize candidate diseases, retrieve disease evidence, reassess, deepen search if rejected, synthesize cited rationale. The paper separately specifies URL syntax and HTTP HEAD verification. | `diagnosis.py:53–221,364–431`, `diagnosisGene.py:381–448`, `tools/llm_agent.py:Check_Agent`, `api/interface.py`. Page retrieval in `tools/page_fetch.py` serves evidence collection. The final completion alone does not establish the paper's URL check. |
| §§2.2–2.10, 4, 8.9, 9 | Recall at ranks 1, 3 and 5 across literature, reports and clinical centers. Paired HPO and VCF cohorts of 168 and 162 cases. Physicians reviewed reference relevance and reliability on 180 cases. The study describes de-identification, consent, controlled access and local-only inference for both hospital cohorts. | `eval.py:25–37` obtains rank from an LLM. Human review and local hospital deployment are study procedures outside this evaluator. |

## Gate decision

The mandatory offline execution condition fails even for structured HPO alone. Both launchers select only remote providers and wire in OpenAI query embeddings. The actual ranking, case acceptance, disease reassessment and final evidence synthesis depend on these calls. The README describes custom local hosting as an interface modification, and reports a 16-card deployment for its local host. A synthetic patient cohort would still need these inference services.

The gene path adds an external scoring engine. README lines 27–37 specify 16 GB minimum RAM and lines 110–114 describe about 20 GB of downloads. The Java command at `tools/exomizer_inference.py:263` sets an 8 GB heap ceiling, which is not a measured peak. Keeping only cosine lookup or parsing precomputed gene panels would omit the paper's central reasoning loop. This is a source-based exclusion. No model downloads, patient data access, Docker builds or benchmark runs were performed.
