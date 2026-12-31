# Source record · private

Daniel Böhringer (December 2026). *Biomechanischer Hornhautzwilling. Finite-Elemente-Modell der Hornhaut: Crosslinking, Tonometrie, Corvis ST, Ektasie und Hornhautchirurgie*. Benutzer- und Methodenhandbuch, version 1.0, Klinik für Augenheilkunde, Universitätsklinikum Freiburg, 54 pp. [Supplied PDF](https://raw.githubusercontent.com/daboe01/HornhautzwillingFEM/main/docs/Hornhautzwilling-Handbuch.pdf). The title page and p. 2 identify a research and teaching manual. The seed lists the venue as *Annals of Biomedical Engineering* (2026) with an empty DOI. No journal imprint or article DOI appears on the manual. The repository bibliography separately cites Frigelli et al. in that journal. The seed venue is unverified and should not be used as an article citation.

Official code at https://github.com/daboe01/hornhautzwillingfem, HEAD b05731967274a47f69b6ffddd75f8f8f3e92db8e verified locally. The three symlinks here reference the prefetched sources. No change was made to the clone.

Copyright © 2026 Prof. Dr. Daniel Böhringer, Klinik für Augenheilkunde, Universitätsklinikum Freiburg. Alle Rechte vorbehalten. Nur für Forschung sowie Aus- und Weiterbildung, kein Medizinprodukt. The source reserves rights. No general redistribution grant was found for the Go modules. Anonymous copies keep a generic rights and use notice. Preserve this attribution privately and resolve reuse permission before public redistribution.

## Manual to implementation

The manual uses unnumbered equations in these sections. Page numbers refer to printed pages.

| Section and physical quantity | Source at this commit | Use |
|---|---|---|
| §1.1 Fig. 1.1, §§3.1, 11, toric anterior sag, K/337.5, quadratic thickness, normal offset, TABO orientation | cornea/config.go, cornea/build.go geometry.sag, thick, Build, Centroid and fem/shell.go PolarMesh | Anatomical coordinate system, original projected centroids, alternating triangles, 9 rings by 20 meridians for throughput |
| §§3.2–3.3 pp. 10–11, 12 layers, matrix µ=0.10 MPa, depth factor 0.38, tensile fiber energy k1/(2k2) [exp(k2 E²)−1], E=I4−1 | cornea/build.go Build and UpdateMaterial, fem/visc.go memStress, fem/shell.go fiberStress, Forces, Tension | Thickness integrals, tension smoothing as implemented, Cauchy half trace. The energy in the manual is idealized. The code smooths at 0.005 and caps the exponential argument. |
| §3.3, pressure normal to shell, bending scaled with (t/0.545)^−2, fixed or 100 N/mm slide constraint, prestress by fixed point | cornea/build.go Build, fem/shell.go SetRef, UpdateBending, Forces and fem/newton.go Solve, triForce, hingeForce, band.factor | Inverse unloaded shape at 15 mmHg, then equilibrated pressure fields. No transient shell viscosity. |
| §§4.1–4.2 pp. 12–13, cone Kmax, minimum thickness and α, stromal dilution | cornea/build.go deriveDiseases, newGeometry, Build | Focal thinning and weakening or swelling. The indentation probe uses tension from these shapes. No extra edema contact term. |
| §7.3 pp. 34, 36–37, two equilibrium moduli and relaxation factors E∞(1+g exp(−t/τ)), force history against increments of h^(3/2), membrane E∞=a T^b | sim/ni.go apexTension, NIAt, NanoIndent, indentVE | Keep averaging and discrete ramp/hold directly. Generalize inputs to four force records. Unknown effective coefficient normalized at 0.01 N/mm replaces a, retain b=0.5273. Local and membrane g fixed at 2.232 and 1.193. Time constants and both equilibrium scales vary independently per replica. |
| §7.3 ramp 300 µN/min, R=500 µm, 25 µm endpoint, 90 s hold, EHZ from 10–98% load and CIT=100(hm−hi)/hm | sim/ni.go indentVE | Fifth unseen load response replayed at original 0.25 s step. |
| §8 pp. 38–40 fixed reference series, §10 pp. 42–43 checks, §§11–12 limitations | sim/series.go, sim/physics_test.go, sim/ni.go NanoIndent | Same-eye pressure changes with equilibrated states. Manual reports 111/190 kPa and 16.7/13.3% at 10/40 mmHg. These are context, not labels for the altered mesh and heterogeneous probes. |

The added inverse problem, corruption process, pressure schedules, parameter ranges and score thresholds are benchmark design. The supplied text describes calibration on sparse data, a slow branch based on older donor tissue, and a limited inflation-rate effect. It does not validate inference from these synthetic scans. No diagnosis, treatment planning, or patient inference is intended. No patient data, UI, external frameworks, or original regression tables are included.
