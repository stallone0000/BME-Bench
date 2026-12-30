"""Post-freeze replication on twelve new draws. Only seed values change."""
from dataclasses import replace
import sys
sys.path.insert(0, "/tests")
import run_verifier

if __name__ == "__main__":
    original = run_verifier.build_hidden_regime_specs
    def unseen_specs():
        return [replace(spec, seed=spec.seed+100000) for spec in original()]
    run_verifier.build_hidden_regime_specs = unseen_specs
    run_verifier.main()
