# Reconstruct a connected arterial lumen

A workstation builds a vascular model from co-registered, dual-phase angiographic predictions. It can only request local 3D blocks. Starting from a proximal seed, follow the arterial tree and recover a single connected lumen suitable for geometric measurements. Late venous enhancement, local contrast loss and uncertain walls can make downstream branches difficult to separate.

Complete the tracing and reconstruction hooks in `/workspace/tracing_functions.py` and `/workspace/assembly.py`. Your code chooses which regions to inspect, then submits corrected probability blocks for weighted assembly. The acquisition budget is finite. Missing a small outlet, including a nearby vein and shifting a wall all carry separate costs.

Read `/workspace/CONTRACT.md` for the API, physical conventions, grading and constraints. Run `python3 smoke.py` for a minimal interface check. Work offline with the installed CPU stack. Only the integrated module hooks are evaluated.
