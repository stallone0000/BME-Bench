from pathlib import Path

c = Path("a-controls")
s = Path("../../tasks") / Path.cwd().name / "solution"
for name, length in [
    ("strong_competent_baseline", 2),
    ("decoupled_or_static", 1),
    ("standalone_bypass", 6),
]:
    x = (s / "lift.py").read_text()
    m = (s / "migration.py").read_text()
    if length < 6:
        x = (
            x.replace(
                "    truth, _ = chain",
                f"    pulses = pulses[:{length - 1}]\n    truth, _ = chain",
            )
            .replace("np.arange(1, 7)", "np.arange(1, len(pulses) + 2)")
            .replace("fit the full trajectory", f"optimize {length} occurrence(s)")
        )
    else:
        m = m.replace(
            "    drift, exchange, mutation = terms(aux)",
            """    from collections import OrderedDict
    from .operators import lift_cm_aux
    axes = OrderedDict((p,aux["drift"][p].shape[0]) for p in "AB")
    aux = lift_cm_aux(axes,[("A","B"),("B","A")])
    drift, exchange, mutation = terms(aux)""",
        )
    (c / name / "lift.py").write_text(x)
    (c / name / "migration.py").write_text(m)
