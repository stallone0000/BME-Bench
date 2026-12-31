"""Isolated submission worker process for closed-loop retinal phantom evaluation."""
import importlib
import os
import resource
import struct
import sys
import traceback
import numpy as np

VOL_SHAPE = (5, 224, 160)
VOL_NBYTES = 5 * 224 * 160

# Protocol opcodes:
# b'I' : init loop -> unpack 2 doubles (target_depth, max_vel), reply b'O'
# b'S' : step -> unpack 1 int + 4 doubles + VOL_NBYTES uint8, reply b'R' + 5 doubles
# b'P' : probe -> run inheritance/interface probe on a synthetic volume, reply b'O' + 1 int (ok)
# b'M' : get ru_maxrss (KiB) -> reply b'M' + 1 uint64
# b'Q' : quit -> reply b'Q' and exit


def read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("Pipe closed unexpectedly")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def write_all(fd, data):
    view = memoryview(data)
    total = 0
    while total < len(view):
        n = os.write(fd, view[total:])
        if n <= 0:
            raise OSError("Short write")
        total += n


def send_error(out_fd, msg):
    enc = msg.encode("utf-8", errors="replace")[:4000]
    write_all(out_fd, b"E" + struct.pack("<I", len(enc)) + enc)


def main():
    if len(sys.argv) != 4:
        sys.exit(2)
    proj_dir = sys.argv[1]
    in_fd = int(sys.argv[2])
    out_fd = int(sys.argv[3])

    # Isolate sys.path so only the copied project files and standard packages are visible.
    sys.path.insert(0, proj_dir)
    os.chdir(proj_dir)

    try:
        geometry = importlib.import_module("geometry")
        oct_mod = importlib.import_module("oct_point_cloud")
        ctrl_mod = importlib.import_module("ros_depth_control")
        pipeline = importlib.import_module("pipeline")
    except Exception:
        send_error(out_fd, "IMPORT_ERROR:\n" + traceback.format_exc())
        sys.exit(0)

    # Verify required classes and inheritance before entering loop.
    try:
        OctPointCloud = oct_mod.OctPointCloud
        SegmentedCloud = geometry.SegmentedCloud
        ROSDepthControl = ctrl_mod.ROSDepthControl
        Loop = pipeline.Loop
        Frame = pipeline.Frame
        if not (isinstance(OctPointCloud, type) and issubclass(OctPointCloud, SegmentedCloud)):
            send_error(out_fd, "CONTRACT_ERROR: OctPointCloud must subclass SegmentedCloud")
            sys.exit(0)
        if not isinstance(ROSDepthControl, type):
            send_error(out_fd, "CONTRACT_ERROR: ROSDepthControl missing")
            sys.exit(0)
    except Exception:
        send_error(out_fd, "INTERFACE_ERROR:\n" + traceback.format_exc())
        sys.exit(0)

    # Instrument SegmentedCloud.__init__ and DepthCalculator.calculate_needle_tip_depth
    # via thin counters to verify inherited cloud construction and pipeline usage.
    counters = {"seg_init": 0, "depth_calc": 0}
    orig_seg_init = SegmentedCloud.__init__
    orig_depth_calc = geometry.DepthCalculator.calculate_needle_tip_depth

    def counted_seg_init(self, seg_volume):
        counters["seg_init"] += 1
        return orig_seg_init(self, seg_volume)

    def counted_depth_calc(self, needle_tip_coords, inpainted_ilm, inpainted_rpe):
        counters["depth_calc"] += 1
        return orig_depth_calc(self, needle_tip_coords, inpainted_ilm, inpainted_rpe)

    SegmentedCloud.__init__ = counted_seg_init
    geometry.DepthCalculator.calculate_needle_tip_depth = counted_depth_calc

    loop = None
    # Signal ready
    write_all(out_fd, b"K")

    try:
        while True:
            op = read_exact(in_fd, 1)
            if op == b"I":
                target_depth, max_vel = struct.unpack("<dd", read_exact(in_fd, 16))
                loop = Loop(target_depth, max_vel)
                write_all(out_fd, b"O")
            elif op == b"S":
                hdr = read_exact(in_fd, 36)
                tick, travel, pending, target, vmax = struct.unpack("<idddd", hdr)
                raw = read_exact(in_fd, VOL_NBYTES)
                vol = np.frombuffer(raw, dtype=np.uint8).reshape(VOL_SHAPE).copy()
                vol.setflags(write=False)
                frame = Frame(tick, travel, pending, target, vmax)
                c_seg_before = counters["seg_init"]
                c_dep_before = counters["depth_calc"]
                out = loop.step(vol, frame)
                if counters["seg_init"] <= c_seg_before:
                    send_error(out_fd, "BYPASS_ERROR: SegmentedCloud.__init__ was not called during step")
                    break
                if counters["depth_calc"] <= c_dep_before:
                    send_error(out_fd, "BYPASS_ERROR: DepthCalculator was not called during step")
                    break
                if not isinstance(out, (tuple, list)) or len(out) != 5:
                    send_error(out_fd, f"OUTPUT_ERROR: expected 5-tuple, got {type(out)}")
                    break
                vals = []
                for item in out:
                    if isinstance(item, (bool, np.bool_)):
                        send_error(out_fd, "OUTPUT_ERROR: boolean output not allowed")
                        vals = None
                        break
                    vals.append(float(item))
                if vals is None:
                    break
                write_all(out_fd, b"R" + struct.pack("<5d", *vals))
            elif op == b"M":
                rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                write_all(out_fd, b"M" + struct.pack("<Q", rss_kib))
            elif op == b"Q":
                write_all(out_fd, b"Q")
                break
            else:
                send_error(out_fd, f"PROTOCOL_ERROR: unknown op {op!r}")
                break
    except Exception:
        try:
            send_error(out_fd, "RUNTIME_ERROR:\n" + traceback.format_exc())
        except Exception:
            pass


if __name__ == "__main__":
    main()
