# Monitor a chest radiography service

A hospital network routes frontal studies through several acquisition and reporting pathways. You have labeled commissioning data for each pathway. Once the system goes live, the ward feeds contain acquisition fields, fixed image descriptors and model predictions. Reports and pathway assignments are unavailable. A change in case mix can resemble a detector problem, and a broken study association can leave the score histogram almost unchanged.

Extend the existing engine in `/workspace/drift/tabular.py` and `/workspace/drift/unify.py`. Return daily pathway proportions for every ward and an uncertainty interval for the standardized performance audit. Each decision is final before the next day arrives. The verifier measures both sustained tracking and response to changes, including errors propagated into distribution and performance estimates.

Read `/workspace/CONTRACT.md` for the interfaces, commissioning endpoints, constraints and scoring rules. Run `python3 smoke.py` from `/workspace` for a small interface check. Keep the implementation offline, deterministic and CPU-only. The data are simulated. The output is for audit prioritization only.
