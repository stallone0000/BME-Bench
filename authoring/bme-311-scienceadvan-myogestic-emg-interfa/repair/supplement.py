import ast, re
from measure import log, fmt, peak, r

out = [
    """### Additional coverage

The two historical cohorts test a different distribution, including abrupt shifts and faster raised-cosine movements. They use the archived grader and original ceilings. Their reported rewards apply only to those regression tests. The public grading results above use the blind verifier and the revised ceilings.

| Historical suite | Reward | Pooled | Worst regime | Seconds | Peak MiB |
|---|---:|---|---|---:|---:|
"""
]
for n, s in [("low-dev", 312692), ("low-fresh-final", 1003361550)]:
    text = log(n)
    assert "reward 1.0" in text
    p, w = re.search(r"pooled \[(.*?)\] worst \[(.*?)\]", text).groups()
    t = re.search(r"seconds (\d+)", text)[1]
    out.append(f"| {s} | 1.0 | {p} | {w} | {t} | {peak(n):.1f} |\n")
out.append("""
Supplementary episodes exercise independent source counts, fine plateaus at 0.10 and 0.25, and live durations of 300, 425, 800 and 1,000 ticks. Each calibration uses 300–1,000 ticks. The two-source variant retains only the first two spatial fields. The four-source variant introduces a separate, shifted dipole with reversed column polarity. These are diagnostic runs outside the 27 checks. All drives and poses satisfy the same actuation tests. Each group of four meets the per-regime limits.

| Physical sources per digit | Detected per digit | Scores |
|---|---|---|
""")
text = log("endpoints")
for count, line in zip([2, 4], re.findall("scores (.*)", text), strict=True):
    assert (
        text.count("estimated dimensions [" + " ".join([str(count) + "."] * 4) + "]")
        == 4
    )
    out.append(f"| {count} | {count} | {fmt(ast.literal_eval(line).values())} |\n")
assert text.strip().endswith("1.0")
out.append("""
## Reproduction and handoff

Build the environment as bmebench-a-bme-311-scienceadvan-myogestic-emg-interfa:dev. From the private task directory use repair/run.sh with the candidate directory name (or oracle), absolute test directory and a new output label. The task tests and repair/holdout provide the repeated suites. The original verifier is in repair/original and the runner mounts its corresponding contract read-only for that regression. The other supplementary tests are in repair/legacy-dev, fresh and repair/edge. Full precision outputs, smoke results and cgroup peaks are in repair/outputs. The solution, test and contract hashes are in repair/freeze.sha256. All public hashes are in PUBLIC-HANDOFF.md.

All reported runs used Docker directly. The historical reviewer’s Harbor verdict predates the repair. Independent acceptance remains with Role B.
""")
(r / "supplement.md").write_text("".join(out))
