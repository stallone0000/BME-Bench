# Reassemble a spatial multiome after loss of field identifiers

A slide scanner retained the chromatin field index and the strip boundaries. Three targeted RNA acquisitions survived in separate stacks. Within each strip the file order of each stack is unknown. Each image can also have a different orientation and crop. Sparse cells, patchy capture, and changes in reagent delivery make even fields from the same tissue look different.

Implement `PanelGEXModel.reconstruct` in `/workspace/encoder.py`. Use the supplied frozen encoder to link peak programs to transcript rates. Account for each acquired field exactly once per round. Recover the field correspondence and spatial frames, infer cell-state probabilities on the chromatin grid, and estimate the probability of a change across each neighboring pair. The inferred state mixture also determines the expression estimate for genes outside the measured panels.

Read `/workspace/CONTRACT.md` for the complete interface, measurement conventions, scoring and limits. Work offline on CPU and leave the implementation in the workspace. Run `python3 smoke.py` for a small interface check. It gives no accuracy estimate.
