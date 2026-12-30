# Stage 0 source audit

Grundmann F, Arjune S, Alkarkoukly S, et al., on behalf of the AD(H)PKD Study Group. “MEDA-PKD: a dynamic, real-time analytics platform for precision care in autosomal dominant polycystic kidney disease.” *npj Digital Medicine* **9**, 791 (2026). DOI [10.1038/s41746-026-03267-0](https://doi.org/10.1038/s41746-026-03267-0).

[Paper PDF](https://freidok.uni-freiburg.de/files/288888/Czpula_xngFO5NDb/s41746-026-03267-0.pdf) and extracted text are linked locally as `paper.pdf` and `paper.txt`. The read-only [official repository](https://github.com/nephro-adpkd/meda) is linked as `upstream-repo`. Verified HEAD `418013eb68d656f5c4252791b26861827ccd5940` matches the seed.

## Paper to source mapping

The paper describes the operators in prose without numbered algorithm or equation blocks. Line numbers refer to the linked text.

| Paper section | Source at the pinned revision |
| --- | --- |
| Methods, Data collection and structure and MEDA database and integration of diverse data sources, pp. 9–10. Standardized visits, laboratory records, plausibility checks and harmonization of survey and hospital records. | `meda/dataclass/dataclass_factory.py` implements feature conversion, nested visit expansion and conversion errors. `meda/utils/regex_date_time.py` parses dates. `meda/utils/unit_conversion/{dimensions.yaml,unit_converter.py}` includes a creatinine factor of 88.4173 µmol/L per mg/dL. `example/study.py` declares baseline and one follow-up, with creatinine in mg/dL. No disease-specific extraction, exposure mapping or clinical QC pipeline is supplied. |
| Methods, MEDA database and integration of diverse data sources, p. 10. Relational backend. | `meda/storage/sql/dto/{dto_factory,dto_base,dto_registry}.py` generates and populates SQL mappings. `example/build_database.py` commits survey data and ends there. |
| Results, Kidney function trajectories, Fig. 2D–E, and Methods, Statistical analyses, lines 1724–1729. Robust date regression using at least three observations spanning a year, daily slope multiplied by 365.25. Untreated analysis uses pre-initiation measurements and reports 958 of 992 slopes strictly between −15 and +5 mL/min/1.73 m²/year. | No eGFR calculation, robust slope estimator, exposure partition or eligibility operator in the checkout. The example's two visits cannot support even one eligible slope. |
| Results, Fig. 3A and Table 2, and Methods, Statistical analyses, lines 1728–1754. Paired before/during slopes versus all measurements in eventual recipients. The latter model uses initiation-relative days, positive elapsed days and a step at initiation, adjusting for age, sex and imaging class. Random intercept and separate slopes, continuous-time AR(1) residuals, REML and delta-method interval. Clinical missing values excluded without imputation. | No implementation of either analysis. No R or Shiny source in the tracked tree. Generic null handling in the factory covers only input conversion. |
| Results, Individual patient dashboard, Fig. 4H–J, and Methods, MEDA visualization. Treatment phases and dose aligned to visits and renal trajectories, with dual authentication and center-restricted patient access. | No dashboard or patient access implementation. The example models center membership as a shared relational record. |
| Results, Fig. 5, and Methods, Integration of omics data. Updated slope comparisons against six-protein predictions. | No biomarker model or longitudinal outcome linkage in the checkout. |

## Gate decision

**SKIP_NON_FIT** due to missing application source. The paper distinguishes the generic transformation and database release from the request-only disease-specific ingestion scripts and dashboards in Code availability, p. 11, lines 1763–1768. Data availability also restricts patient data. The decisive gap is the source. Synthetic observations could substitute for records, but the entire renal analytics engine would have to be authored from scratch. Inspection of the tracked tree and searches of `meda/` and `example/` for eGFR, tolvaptan, slopes, regression and REML found no such implementation. No task files were vendored or built.
