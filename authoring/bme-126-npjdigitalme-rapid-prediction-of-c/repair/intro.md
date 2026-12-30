# Role A repair of the ventricular activation task

## Evidence and scope

This CPU task couples a fixed geometric integral on irregular samples to anisotropic ventricular conduction, three-beat inverse mapping and delayed dual-site lead selection. The seed suggested GPU execution. Native ARM64 CPU execution suffices with no downloads or training. See PROVENANCE.md for the full paper and code crosswalk. The physical surrogate models first arrival, with no claim of cellular simulation, learned spectral inference or clinical validation.

Role B's 24 hearts span 12 paired regimes, including acquisition drift, early and late clutter, missing detections, fiber reversal and substrate contrast. They have 1080–1530 nodes, 8952–12750 segments, 210–240 contacts, 120–255 possible foci and 16–61 permitted leads. The parent verifies both module prefixes, runs the retained CRSNeighborFormat and IntegralTransform on the imaging cloud and supplies projected fiber dyads and tissue fractions. The worker traces the submitted segment response, ModelInference.run, predict, set_Diso and set_pacingsite on each case and checks input immutability. The parent recomputes every field, completion time and lead outcome with its own graph calculation. This shared root container checks ordinary integration but cannot isolate hostile code.

## Failure and repair

The original solve reproduced material 3.916427384829255 and baseline 0.8710301841201857 on seed 704620 in Docker. Focus 599 was correct. The fifth conductivity was 1.98941 versus 1.83116. The original coarse fit repeatedly hit the upper bound, and extra fine steps alone still gave material 3.22654. Modeling only independent clocks overweights smooth drift. A spatial correction alone improved heart 10 but failed on the higher-jitter heart 16.

The final joint fit eliminates a spatially correlated clock field with an independent contact component. It estimates jitter from selected within-contact differences, scaling a regional contrast penalty for weakly observed tissue. Two joint starts, one probe-based and one reinitialized from all beats, compete on integrated observation likelihood. The latter addresses poor initial assignments found in an additional development set starting at 925371. Near the end of the fit, soft edges of the permitted clutter intervals also supply timing information. The solver uses only the current case. Segment physics and lead optimization remain unchanged.

