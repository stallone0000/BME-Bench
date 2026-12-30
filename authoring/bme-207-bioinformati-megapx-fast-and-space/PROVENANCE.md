# Private source record

Ahmad Lutfi, Tanja Holstein, Sandro Andreotti and Thilo Muth. MegaPX: fast and space-efficient peptide assignment method using IBF-based multi-indexing. Bioinformatics (2026), btag134. DOI 10.1093/bioinformatics/btag134 (journal metadata from the seed). The linked paper.pdf and paper.txt are the April 19 2025 bioRxiv version, DOI 10.1101/2025.04.14.648734. Section and equation numbering below refer to that full text. The supplied file ends with references on p.13. It cites supplementary Algorithm S1 but does not include its listing.

Official https://github.com/rki-mf2/megapx at dcb1846411ff13291f264df4d6c7f0dcc7c90784 (local HEAD verified). Source remains read-only. No pretrained models are needed for the peptide-to-bin stage.

| Paper | Pinned tree | Task treatment |
|---|---|---|
| Materials and methods, De novo peptide sequencing, pp. 2–3 | src/hibf/hibf_util.cpp:823–890 reads already sequenced peptides | Input begins downstream of spectrum interpretation. No new spectrum model or clinical use claim. |
| Classification task, Interleaved Bloom filter, Eqs. 1–2 and Fig. 1 | src/hibf/hibf_util.cpp:71–75,276–345 computeBinSizeIBF and buildSingleIBF | The paper models p=(1−(1−1/n)^(hm))^h for m inserted keys and h hashes in n bits. The upstream inverse rounds up for the largest bin. We expose sizing as a design variable and measure actual collisions. The insertion loop runs on a portable 64-lane implementation in place of network-fetched SeqAn. |
| Peptide classification, pp. 3–4, Eqs. 3–6 | src/hibf/hibf_util.cpp:939–1015, HIBF::multiIndexing | Hit counts per peptide and bin, threshold lookup and per-bin totals. Use exact percentage comparison as printed in Eq. 4, correcting upstream floor. Preserve query multiplicity. |
| Peptide classification, BLOSUM62 extension p.4 | data/matrix/blosum62, src/mutate/sequence.hpp, src/mutate/mutate.cpp:52–169,566–619,804–857 | Retain matrix loading, sorted recursion, original word, separator handling and unique forward hashes. Relative score cutoff normalizes for residue composition. |
| Multi-indexing classification pp.4–5, Fig. 2, workflow and pointer to S1 | src/hibf/hibf_util.cpp:823–1015 and src/megax_util/minimiser_hashes.hpp | Replace fixed contiguous splits by solver-designed shared bins. No minimization. Recombine before thresholding. |
| Experiments pp.5–9, error-free and error-tolerant, similar proteomes | same multiIndexing and mutateSingleSequenceHashes paths | Synthetic protein panels with shared domains, conserved and variable fragments, short and noisy queries. No patient data or pathogen targets. The study's 5-mer scale, proteome boundaries, approximate screening and exact confirmation motivate the contract. Neither reported clinical observations nor paper benchmark times are acceptance thresholds. |

## Upstream license for the benchmark bundle

MIT License

Copyright (c) 2024 Ahmad Lutfi lutfia95.github.io/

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
