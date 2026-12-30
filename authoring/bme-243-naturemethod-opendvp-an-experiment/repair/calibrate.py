from pathlib import Path
import re, sys

t = Path(sys.argv[1])
pairs = [
    ("0.1005", "0.0705"),
    ("0.1200", "0.0815"),
    ("0.1375", "0.1240"),
    ("0.1460", "0.1350"),
    ("0.1335", "0.1180"),
    ("0.1440", "0.1275"),
    ("0.1160", "0.1065"),
    ("0.1270", "0.1150"),
    ("0.0640", "0.0515"),
    ("0.0710", "0.0655"),
    ("0.1680", "0.1100"),
    ("0.2000", "0.1340"),
]
for src, dst in [
    ("original_grade.py", "tests/grade.py"),
    ("original_contract.md", "environment/CONTRACT.md"),
]:
    s = Path("repair", src).read_text()
    for old, new in pairs:
        assert s.count(old) == 1 and float(new) < float(old)
        s = s.replace(old, new)
    if src.endswith(".md"):
        s = (
            s.replace(
                "combining both slides within niche.",
                "combining both slides within niche (at least 51 of 72 sites). A retained protein may have zero detections in a slide–niche group or across an entire other niche.",
            )
            .replace(
                "Distances use the recorded float64 coordinates.",
                "Distances use float64 hypot of the differences of the recorded coordinates. Only equal computed distances tie.",
            )
            .replace(
                "The case calls are sequential,",
                "On repeating an assay after the others, the maximum absolute difference for each output must be at most 1e-10. The case calls are sequential,",
            )
        )
    Path(t, dst).write_text(s)
