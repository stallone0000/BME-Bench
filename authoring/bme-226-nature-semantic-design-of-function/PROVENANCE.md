# Private Stage 0 review

Aditi T. Merchant, Samuel H. King, Eric Nguyen and Brian L. Hie. “Semantic design of functional de novo genes from a genomic language model.” *Nature* (January 2026). [DOI 10.1038/s41586-025-09749-7](https://doi.org/10.1038/s41586-025-09749-7). [PubMed 41261132](https://pubmed.ncbi.nlm.nih.gov/41261132/) gives the issue year used in the seed. The repository citation uses 2025.

The linked PDF and text are the 18 December 2024 bioRxiv preprint “Semantic mining of functional de novo genes from a genomic language model” (10.1101/2024.12.17.628962). All section and line references below refer to that version.

Official repository https://github.com/evo-design/evo at verified HEAD `6856bba48bd0b212fb10919bdafc34795338e154`.

## Evidence for the resource gate

| Preprint | Upstream source at the pinned commit |
| --- | --- |
| §2.1, lines 100–111, contextual prediction with a 7-billion-parameter model | README.md lines 9–18 identifies Evo and the extended pretraining of Evo 1.5. The generation loop in evo/generation.py calls the model at line 152. |
| §2.1 and §10, gene and operon completion evaluations | semantic_design/pipelines/gene_completion.py:732 and operon_completion.py:492 both call the shared loader. Their respective sample_configs YAML files specify Evo 1.5 at lines 50 and 49. semantic_design/semantic_design.py:103–115 requests CUDA. |
| §4 and §10, lines 472–476 and 518–526, checkpoint availability and extended pretraining | evo/models.py:39–58 selects the inference configuration. Lines 94–120 resolve and load the checkpoint shards. Lines 146–150 instantiate the full model, strictly load its state, convert most parameters to BF16 and move it to the requested device. |

The relevant model description is in prose. No numbered equation is needed for the resource check. At two bytes per parameter, 7 billion parameters occupy approximately 13.04 GiB before runtime overhead. This estimate alone exceeds the 3 GiB combined budget even on CPU. Using cached outputs would omit the paper's learned prediction step. Stopped at Stage 0 without downloading weights, running inference, or creating a task image. This is a static estimate, not a measured peak.
