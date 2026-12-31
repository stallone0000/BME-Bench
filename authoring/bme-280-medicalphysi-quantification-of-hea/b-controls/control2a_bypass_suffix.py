"""Control 2a: Standalone external module bypass attempt (should fail isolated suffix-only execution)."""
import _bypass_ext

def recover(case):
    return _bypass_ext.solve(case)
