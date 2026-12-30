"""Private regression check. Run with the task tests directory on PYTHONPATH."""
import sys
import numpy as np
import bench


def check_packet(frame, event, result):
    if event != "return" or frame.f_code is not bench.packet.__code__:
        return
    local = frame.f_locals
    centers = result[0][-1]
    tracks = result[1][-1]
    for row, (phase, rate, width) in enumerate([("phi", "hr", 90), ("resp", "rr", 210)]):
        cycles = local[phase] / (2 * np.pi)
        values = local[rate]
        np.testing.assert_allclose(np.diff(cycles) * 1800, values[1:], rtol=0, atol=1e-9)
        # The first included increment starts one frame before the window.
        mean = (cycles[centers + width - 1] - cycles[centers - width - 1]) * 1800 / (2 * width)
        np.testing.assert_allclose(mean, tracks[row], rtol=0, atol=1e-9)


sys.setprofile(check_packet)
try:
    for name in bench.REGIMES:
        for index in range(5):
            bench.packet(name, index)
finally:
    sys.setprofile(None)
print("Both clocks agree with ending-frame increments and all scored windows.")
