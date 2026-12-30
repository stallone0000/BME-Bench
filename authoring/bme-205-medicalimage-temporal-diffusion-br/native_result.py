from pathlib import Path
import json

for mode in ("oracle", "nop"):
    root = Path("recheck/native") / mode
    data = json.loads((root / "result.json").read_text())
    assert data["stats"]["n_errored_trials"] == 0 and data["stats"]["n_completed_trials"] == 1
    (path,) = root.glob("*/verifier/results.json")
    result = json.loads(path.read_text())
    reward = float(path.with_name("reward.txt").read_text())
    assert reward == float(mode == "oracle")
    counts = result["counts"]
    if mode == "oracle":
        assert counts["pass"] == counts["total"] == 82
        assert result["summary"]["sla"] == json.loads(Path("recheck/dev1.json").read_text())["summary"]["sla"]
    print("Harbor 0.28.0", mode, "reward", reward, "passed", counts["pass"], "/", counts["total"],
          "seconds", result["summary"]["elapsed_sec"], "RSS GiB", result["summary"]["peak_rss_gib"])
