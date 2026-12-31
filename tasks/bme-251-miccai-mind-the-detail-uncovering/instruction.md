In a heavily accelerated follow-up knee MRI, focal contrast changes can overlap local phase shifts and subtle misregistration. Several reader-marked regions can fold onto the same tissue. A bright structure in a magnitude image may be a phase artifact.

Complete the search policy in `/workspace/method.py` so the existing multicoil engine produces two bounded, data-consistent alternatives for each slice. Preserve the complex tissue and its fine structure in the midpoint. The alternatives should bracket real contrast changes with the right spatial pattern while keeping other tissue stable. This is a synthetic research benchmark.

Read `/workspace/CONTRACT.md` for the complete interface and acceptance criteria. Only the policy module is submitted. Leave the engine and physics unchanged. Use deterministic CPU computation with installed libraries. Run `python3 smoke.py` for a tiny interface check.
