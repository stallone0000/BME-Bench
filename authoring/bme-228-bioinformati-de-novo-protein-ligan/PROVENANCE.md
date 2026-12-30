# Private Stage 0 record

Jakob Agamia and Martin Zacharias. “De novo protein ligand design including protein flexibility and conformational adaptation.” *Bioinformatics* (2026). [Journal DOI](https://doi.org/10.1093/bioinformatics/btag027) from the seed. The supplied full text is the [8 January 2026 preprint](https://doi.org/10.64898/2026.01.08.698398). Section and equation numbers below refer to that version.

[Official repository](https://github.com/jakobagamia/ai-mclig) at verified HEAD `8bb8111d5020ec42cd566c9f577fd5ff2d0104e4`. The three local links point to the prefetched PDF, text and read-only checkout.

## Source correspondence

Paths in the first four rows are relative to `Model/`.

| Paper | Source and interpretation |
|---|---|
| §2.1, Eq. 1 | `Basic_sim/Monte_carlo.py` manages the search. `Basic_sim/main_functions.py:26–101` dispatches atom, bond, chain, junction and ring changes implemented with `Basic_sim/utility_functions.py`. For a worse proposal the code uses exp(β × (new − old)), consistent with a positive loss in Eq. 1 despite the prose sign ambiguity. |
| §2.2, §3.4 | `Fragment_based_sim/Monte_carlo.py` tracks the best molecule and attachment state, resetting after 50 steps. `Fragment_based_sim/main_functions.py:14–90,91–end` implements fragment joining and removal with placeholder handling in `utility_functions.py`. Both operations rescore the complex. |
| §2.3, Eq. 2, §§3.2–3.4 | Both variants’ `score_functions.py:16–103,124–end` rebuild the complex and use the maximum aggregate confidence with accessibility, solubility and drug-likeness terms (default weights 0.8, 0.1, 0.05, 0.05). §3.2 reports only an average association with affinity. §3.3 cautions that accessibility does not guarantee synthesis. No clinical safety endpoint is specified. |
| §3.1, Table 1 | The separate ligand recovery experiment replaces protein scoring with atom-pair Dice. Both `score_functions.py:106–110` helpers instead use 1024-bit radius-2 Morgan fingerprints. The two full drivers import the helper but never invoke it. Recovery cannot test protein conformational adaptation. |
| §2.4, §§3.2–3.4, Figs. 1–3 | `Result/Correlation`, `Result/MMGBSA`, `Result/RMSD` and the simulation result directories contain evaluation data and plotting scripts. The reported 20 ns dynamics and 750-frame rescoring are separate validation, with no replacement complex prediction engine here. |

## Gate decision

Both full drivers call the biased scorer at initialization and during search. The restrained and unrestrained CUDA calls explicitly enable ESM embeddings. The [pinned chai-lab 0.5.1 loader](https://github.com/chaidiscovery/chai-lab/blob/v0.5.1/chai_lab/data/dataset/embeddings/esm.py#L26-L62) loads the entire facebook/esm2_t36_3B_UR50D model and moves it to the device. At even two bytes per parameter, about 3 billion parameters occupy approximately 5.59 GiB before activations or folding. This exceeds both limits regardless of sequence length. No checkpoint is bundled. Without CUDA, lines 59 and 103 of both scoring files return random values.

Section 3.3 also reports roughly 20 hours per 2,000-step run on an RTX 4090. This is paper context, not a GB10 measurement. The memory incompatibility alone triggers SKIP_NON_FIT. No weights downloaded, image built or task published.
