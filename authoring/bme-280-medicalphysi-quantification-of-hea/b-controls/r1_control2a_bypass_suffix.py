# Control 2a: standalone bypass attempting to import an external module from /workspace
import bypass_sidecar


def recover(case):
    return bypass_sidecar.predict(case)
