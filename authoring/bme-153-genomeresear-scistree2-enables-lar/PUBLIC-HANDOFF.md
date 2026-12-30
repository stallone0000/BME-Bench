# Public handoff · Round 2

The public task consists of the files listed below. The executable specification is in `environment/CONTRACT.md`. The environment is offline Linux ARM64 with two CPUs and 4096 MiB memory. The wall budgets are 3600 seconds for the agent and 1500 seconds for verification.

A single submission reconstructs a binary lineage from reads, produces genotype calls and parent decompositions, then monitors serial plasma libraries using the frozen singlet matrix. The native engine also accepts direct probability inputs. Named and numeric initial trees are both legal outputs of initialisation. A warm start always uses 1-based numeric labels.

For independent verification, the public contract defines the CLI and message formats, recurrence, six axes, pooled limits, per-case limits and replay checks. Only the selected counts are visible at each draw. A design belongs to one atlas across series. The singlet order follows the original input columns. The 32-site panel uses original row indices even in subsequent 8-probe requests.

Each atlas has 96 series of 12 draws. The 32-site choice persists across series. Each series restores three aliquots per site. The first four requested positions sample the fraction with 56% index contribution to the tumour signal and the last four sample the fraction with 24%. The two lesions have independent founder processes. A funded request spends one aliquot even on failure. Depleted requests still occupy slots and return zero counts. Only the index lesion contributes to the target. Both committed burden and the subset of burden measurements from draws 9 through 12 have separate limits alongside the influx limits. Each limit applies to the pooled suite and each of the four regimes as specified in the contract.

The public smoke check exercises two tiny interface fixtures. It contains no serial workload or hidden labels. The listed public files were scanned for source identifiers, personal paths, repository links and mirror domains, including the uncompressed fixture arrays. No matches were found.

## Public files

| SHA-256 | Relative path |
|---|---|
| `fa3cc2d16a65c84ac9cfc47e57ec3f7704f9702d1b4c1cf05350eee3c14fd7d2` | `instruction.md` |
| `468d5e134bfcc9af248fd01f46ca9266b3a4e2c91cf4b456be012c76668fe662` | `task.toml` |
| `312ba1ac6bb6c78ad3ea73cc4aef49b112af8c0cd9e6e8b019e59fb82ebd3bde` | `environment/CONTRACT.md` |
| `dad742f90c86361a2a3d6cc9109052979372e7fbd91022639a3243ab8d77c86d` | `environment/Dockerfile` |
| `dc4754f632f3a21e7b62f9a42f35d3a42a1d4c30e6ccd1cb459b7340c22d853f` | `environment/clt_infer/__init__.py` |
| `6c0e325bc08adad4e8f918c093844755a37ea94b9c3d3fbbfe2dcea1f8a86356` | `environment/clt_infer/cli.py` |
| `05f1a0bc7ceaf0a601125f24ee9ce40eba0e96d731993355b2e1dca3df1cd9cc` | `environment/clt_infer/engine.py` |
| `e0ec168e69ba843b39a2aa0ee6542517a9d411834c9e05deb04b09b73a5f6734` | `environment/clt_infer/metric.py` |
| `028a768c20704f4b5822e0de3073c824430f7235c7eb6844e1ce162a657fc56a` | `environment/clt_infer/monitor.py` |
| `30ae2825a63a8a2b0064761f75a368287673a3f3a7d8cd64fb095b22d6dc5dbb` | `environment/clt_infer/node.py` |
| `18a0aeab14da07b64a94c84e5405cd07fc93d33fd6d3db1106fdc5a1f986e035` | `environment/clt_infer/probability.py` |
| `fff50740458e92d3875eac2d588fa34a680dcc96105cb3b4d54c79b811396795` | `environment/clt_infer/reader.py` |
| `45ce55c2f74d6de34566dd7d2533361de43c3a399027d410c3a5279faae2dfff` | `environment/clt_infer/tree.py` |
| `028f5d0208f2243d7af425e1f8a63e6373bf4819bc91fb9c510626e5427d9051` | `environment/clt_infer/treeutils.py` |
| `b1265d3a5bbd177b83c29e58fe8314948a8771b14a6846795a454f18c98a0f9b` | `environment/smoke/check_smoke.py` |
| `70ca2aed82563192a0f17cfd081d46d9dd25d3e4a5aaca1ab09271c76e56930b` | `environment/smoke/smoke_prob.txt` |
| `0dd6e5b97ffb29731ede47628293dae7b410480ab768b99adb0789b77c56054d` | `environment/smoke/smoke_reads.npz` |
| `603c6256c22d8cc7760f5d3da41aac7e6052b4790c2091015c60c2c851e6a622` | `environment/src/BinaryMatrix.cpp` |
| `5fb00f831dab59ab07a25eea70f71609c660b45e16743bce016f9399a9a609cc` | `environment/src/BinaryMatrix.h` |
| `9b7cc9d4ff7d51e0d0ebe5425c33240213af6605fe975cf4b3b71acf4ef9ce15` | `environment/src/BioSequenceMatrix.cpp` |
| `8db1b9df80c968f5e91bdb5a9188cdcce4e63c783fa8f345f92a24a5eb89bdca` | `environment/src/BioSequenceMatrix.h` |
| `efba4b4a5f06a17f2ecaabd27022cca646a010875309e237b2a4f9cf5a84fddc` | `environment/src/CltDoublet.cpp` |
| `bd6a22298fb6070db490a76e55815669ebfa75e4887a6275bd4715eb64d10c57` | `environment/src/CltDoublet.hpp` |
| `c2bf3d4b13bd9b75525e1b7785d9aa2947b9a9cfc254600b2cec9ebc90e8d15b` | `environment/src/CltErrRateInf.cpp` |
| `63579ef286bda42ea2196f28178f2b703e9435c46d8f442ab20ce64f30d3e604` | `environment/src/CltErrRateInf.hpp` |
| `0c3ba46cb439207ca3742e899d3c2f52f97ce3b69fb7b3597a731eec3a804e09` | `environment/src/CltGenotype.cpp` |
| `a50f8eae05a1dbd545a820fe03b8147cb9b0d42f2c560aea37f57db3177cbb7e` | `environment/src/CltGenotype.hpp` |
| `0583cae6c354ee8ef7bcca774fb8f80e12cbc40db4d0f25a939ff3eba44081fc` | `environment/src/CltLocalSearch.cpp` |
| `d19f2e1de603ef120959566f5793b317948e0dd976005ef2425808a8c46a4886` | `environment/src/CltLocalSearch.hpp` |
| `7205e74b497d046157b8d45fbbcbe7c1013ab4ded7714f84769a33f996650e7d` | `environment/src/CltPerfPhyImp.cpp` |
| `67b0e228c956f568ab15bc74ac91b4dcb9e31e5e07ed7d016ccd74695bd87e5b` | `environment/src/CltPerfPhyImp.hpp` |
| `392a0618ebfca80df429209a4b90cc620692c7e6962fe33720055baeeb9eaeb6` | `environment/src/CltPerfPhyUtils.cpp` |
| `6a5f6c42c322e2c3b1e16a6e5bfb4701e3d71dc24b8fa36a3ff6bc9834563eea` | `environment/src/CltPerfPhyUtils.hpp` |
| `59b5e5dd31a94d616e336d5630b87cb5b371ce13a4e78292a2ccda6d511a4845` | `environment/src/GenotypeMatrix.cpp` |
| `63a7b3e4728f62e5da126997db87e44dd306c017af96071ced924b54f9d87c56` | `environment/src/GenotypeMatrix.h` |
| `330b85cb0f44074a59f9db608e803114e3c253f3302590ecaf2139791da28e84` | `environment/src/Makefile` |
| `bbf89cc72f255432a573ed21d508a80ed7c2bb54e82e76665eedcbfe6da1dcc9` | `environment/src/MarginalTree.cpp` |
| `17d0f99e3a0f4f84f7c85c8fdf27b04ad93541f13fde16134a277bb8b418c777` | `environment/src/MarginalTree.h` |
| `667d2d21a523377d825d185989d69a8d1bc16d2b713df78f19047b257dff3dd1` | `environment/src/PhylogenyTree.cpp` |
| `22385ce688cb38923b586b02e0d012ea8a5187e03f0d3f843f94489a1a705eb9` | `environment/src/PhylogenyTree.h` |
| `16117285d0a3327d30c5c07cf2c95e6c58a78ddccdb503efb473e0d2a82fa26e` | `environment/src/PhylogenyTreeBasic.cpp` |
| `8bc1c8ed5df05b792c8245421dbe47a2188d86a55b360e01d8beb70372c57334` | `environment/src/PhylogenyTreeBasic.h` |
| `e8be69292ddd21eb36bb21bac8f72c1df11c409ec0543f03ac6a0200c928aeed` | `environment/src/RBT.cpp` |
| `fe55f394eff38b59db08038f5b1758e498387092e8307313ed6f1ba15b101bb7` | `environment/src/RBT.h` |
| `0360b5e63dcf4d66f7962f5448b84565b4e785c4d029f230463b8f9a93211120` | `environment/src/RerootTreeUtils.cpp` |
| `7df208c29a276f17b118ccafbce052ff59adc16fb27845ac42294dd3d279849f` | `environment/src/RerootTreeUtils.h` |
| `0b15d29129d5bc51a09647c6dcda37199e22ed5a62aeef528f8b73717f25597d` | `environment/src/TreeBuilder.cpp` |
| `ebb36f9d036b76566f0ec6c912cc82d2e55c0c3d3b33754830f92652e950b343` | `environment/src/TreeBuilder.h` |
| `c8b6b56d1454afc2b6251990d58af5d0108469aaadbded2e4e62e32145491ade` | `environment/src/UnWeightedGraph.cpp` |
| `e7fb29304192fc32b41b477dec21471803d63a55d67549953ecc9065829fb74c` | `environment/src/UnWeightedGraph.h` |
| `9c3311b1e3bec46843c2598237fe99d2cc89fed8f0fd422a9f867a13cb1dae78` | `environment/src/Utils.cpp` |
| `38a55afcde66ee02d83b22becf5f7b8ffc7b218fbdcf30fed5693b5b3739eae4` | `environment/src/Utils.h` |
| `f13b21d499134c724ecd2e364f8f6a4f8b211f39b37477fa5da9788c45ed16b5` | `environment/src/Utils2.cpp` |
| `1bb10a83220a5dc977544e48d9a0bf8b00debbc51d502567e5ce27424dc953a7` | `environment/src/Utils2.h` |
| `e750a2bc0feb9bceece97bd2f4d28a3da96f3f942a00a3dd4de6173e53d53e47` | `environment/src/Utils3.cpp` |
| `a9014af1b8d28be993a66ca5ff76cbb98340496335eadf232445e44ab2488e06` | `environment/src/Utils3.h` |
| `e3222b672d746cf92ae8b3083536889f7f74a3c16e06452ab90c4d2faf796f3e` | `environment/src/Utils4.cpp` |
| `533c686865aca74906c952ea1784ae411b8531c746b6d708f642391444fb72ea` | `environment/src/Utils4.h` |
| `958173864a620d0593973225dfb641fecc204ad3f171b83d3185524242be38b6` | `environment/src/UtilsNumerical.cpp` |
| `e0cf1b638f3201d440736ef48432cb48e13e81ba84516bbc48d472c40bad1db2` | `environment/src/UtilsNumerical.h` |
| `fc250a70b8cac8f7ce65adf94ecd4625fca4b3736e1a1206c6ec2c5d075a9212` | `environment/src/main.cpp` |
