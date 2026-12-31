# Private Stage 0 review

Lobentanzer S, Feng S, Bruderer N, Maier A, BioChatter Consortium, Wang C, Baumbach J, Abreu-Vicente J, Krehl N, Ma Q, Lemberger T, Saez-Rodriguez J. A platform for the biomedical application of large language models. *Nature Biotechnology* 43(2), 166–169 (2025). [DOI 10.1038/s41587-024-02534-3](https://doi.org/10.1038/s41587-024-02534-3) · [PubMed 39843580](https://pubmed.ncbi.nlm.nih.gov/39843580/).

The supplied [full text](https://arxiv.org/pdf/2305.06488.pdf) is the manuscript generated 17 February 2024 (0cdd377). The line numbers and figures below refer to the linked paper.txt from that version. Its Fig. 3 and the published Fig. 2 use different benchmark results.

[Official server repository](https://github.com/biocypher/biochatter-server) at verified HEAD `9f90193e879fa778e9a0f5f933cdbf041d7ea458`. The manuscript distinguishes the Python library (lines 350–357) from the web backend (369–379). This checkout's pyproject.toml declares server 0.5.5 and depends on biochatter 0.8.0.

## Paper to checkout mapping

| Manuscript section and operation | Source in this checkout and implementation boundary |
|---|---|
| Introduction and Results, Figs. 1–2, Methods Applications (lines 89–165, 359–379). Compose history, prompts and auxiliary evidence to support biomedical research questions. | app.py exposes FastAPI routes. src/conversation_manager.py handles session lookup. src/conversation_session.py:77–184 constructs an imported conversation, sets messages and calls self.chatter.query, then requests injected context. |
| Methods Knowledge Graphs (436–458), Supplementary Note 1 (969–1027). Select entities and relations, estimate properties and form a schema-constrained query respecting edge direction. | src/kg_agent.py:9–52 reads a Schema_info node via a fixed query and checks connectivity. src/conversation_session.py:227–256 passes the schema to imported RagAgent. The paper's prompts.py query generator is absent. |
| Methods Retrieval-Augmented Generation (460–502), Supplementary Note 2. Split manuscripts, embed fragments, retrieve relevant evidence within context limits and inject it. | src/document_embedder.py:2–39 forwards settings and documents to imported DocumentReader and DocumentEmbedder. src/conversation_session.py:195–225 configures RagAgent. The named vectorstore.py, vectorstore_agent.py, database_agent.py and rag_agent.py implementations are absent. |
| Limitations (322–333), Deployment and Model Chaining (504–531). Independent checking can still produce errors. The paper calls for human oversight and discusses local deployment for privacy. | src/conversation_session.py:6–12, 119–172 delegates generation to external conversation classes. No local factual adjudication engine or calibrated clinical safety operator is included. |
| Results Fig. 3 and Methods Benchmarking (381–434). Compare multistep and schema-only query generation across models, prompts, data and quantizations, typically five repeats at low temperature. | The paper locates the benchmark in the separate library and the datasets in a separate workflow. tests/ and unittests/ exercise conversation management and configuration, including mocked model calls in unittests/test_conversation_session.py:45–98. |

The manuscript describes these operations in prose and provides no numbered governing equations. The Stage 0 skip follows from missing core source. A deterministic replacement for query generation and semantic retrieval would supply the evaluated algorithms outside this checkout. This finding requires no assumption about ARM64 compatibility or measured model memory.
