Recover cell-specific perturbation responses from pooled single-cell imaging assays. Each plate has untreated cells, a calibrated neural transport field and two noisy detector histograms per well. Several exposure groups were pooled before acquisition. No treated cell is paired to an untreated cell. The lab needs the full response at nine doses, including four absent from the assay.

Implement the missing distance calibration in `/workspace/panel/ot.py`. The existing geometry and readout interface are fixed. Your output drives a 48-marker reconstruction for every cell. Preserve phenotype order within each gate and enforce dose consistency while recovering both the population shift and its local variation.

Read `/workspace/CONTRACT.md` for the data model, mandatory constraints, numerical scores and limits. Work offline on CPU. Run `python3 smoke.py` from `/workspace` for an interface check. The starter passes that check with a zero field. Quality is measured on separate plates.
