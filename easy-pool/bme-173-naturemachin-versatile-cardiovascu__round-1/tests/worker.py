"""Isolated candidate execution worker communicating frame-by-frame over binary stdin/stdout."""
import hashlib
import os
import pickle
import resource
import struct
import sys
import time
import traceback

import numpy as np
import torch


def _recv_msg(stream):
    hdr = stream.read(8)
    if not hdr:
        return None
    (n,) = struct.unpack("<Q", hdr)
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF")
        buf.extend(chunk)
    return pickle.loads(buf)


def _send_msg(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<Q", len(data)))
    stream.write(data)
    stream.flush()


def _hash_array(arr):
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()


def _hash_packet(pkt):
    out = {}
    for k, v in pkt.items():
        if isinstance(v, np.ndarray):
            out[k] = _hash_array(v)
    return out


def _state_dict_sha256(module):
    h = hashlib.sha256()
    for v in module.state_dict().values():
        arr = v.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
        h.update(arr.tobytes())
    return h.hexdigest()


def main():
    # Isolate sys.path to /workspace only (never include /tests)
    sys.path = [p for p in sys.path if not p.startswith("/tests")]
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    # Redirect any stray candidate print() to stderr so binary protocol on stdout stays clean
    sys.stdout = sys.stderr

    t_import0 = time.perf_counter()
    try:
        import network
        from engine import Engine

        torch.manual_seed(0)
        with torch.inference_mode():
            model = Engine().eval()
        startup_sec = time.perf_counter() - t_import0

        is_nn_module = isinstance(model, torch.nn.Module)
        has_diffmodel = hasattr(model, "diffmodel") and isinstance(model.diffmodel, network.Backbone)
        if not is_nn_module or not has_diffmodel:
            _send_msg(stdout, dict(ok=False, error="Engine must subclass nn.Module and own network.Backbone diffmodel"))
            return

        init_wt_hash = _state_dict_sha256(model.diffmodel)
        all_cpu = all(p.device.type == "cpu" for p in model.diffmodel.parameters())
        in_eval = not model.diffmodel.training

        hook_state = dict(batch_items=0, calls=0, all_eval=True, levels=set())

        def _fwd_hook(mod, args, kwargs, output):
            x = args[0] if len(args) > 0 else kwargs.get("x")
            dstep = args[1] if len(args) > 1 else kwargs.get("diffusion_step")
            if isinstance(x, torch.Tensor):
                hook_state["batch_items"] += int(x.shape[0])
            hook_state["calls"] += 1
            if mod.training:
                hook_state["all_eval"] = False
            if isinstance(dstep, torch.Tensor):
                for val in dstep.detach().cpu().reshape(-1).tolist():
                    hook_state["levels"].add(int(val))

        model.diffmodel.register_forward_hook(_fwd_hook, with_kwargs=True)

        _send_msg(
            stdout,
            dict(
                ok=True,
                startup_sec=startup_sec,
                init_wt_hash=init_wt_hash,
                all_cpu=all_cpu,
                in_eval=in_eval,
            ),
        )
    except Exception:
        _send_msg(stdout, dict(ok=False, error=traceback.format_exc()))
        return

    # Track returned step arrays within a stream to verify candidate never retroactively mutates earlier outputs
    prev_outputs = []
    cum_infer_sec = startup_sec

    with torch.inference_mode():
        while True:
            msg = _recv_msg(stdin)
            if msg is None or msg.get("cmd") == "quit":
                rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                final_wt_hash = _state_dict_sha256(model.diffmodel)
                _send_msg(
                    stdout,
                    dict(
                        ok=True,
                        cum_infer_sec=cum_infer_sec,
                        peak_rss_mib=rss_kb / 1024.0,
                        final_wt_hash=final_wt_hash,
                    ),
                )
                return

            cmd = msg["cmd"]
            try:
                if cmd in ("generate", "start"):
                    pkt = msg["packet"]
                    pre_hashes = _hash_packet(pkt)
                    hook_state["batch_items"] = 0
                    hook_state["calls"] = 0
                    hook_state["all_eval"] = not model.diffmodel.training
                    hook_state["levels"] = set()
                    if cmd == "start":
                        prev_outputs = []

                    t0 = time.perf_counter()
                    if cmd == "generate":
                        paths = model.generate(pkt)
                    else:
                        paths = model.start(pkt)
                    dt = time.perf_counter() - t0
                    cum_infer_sec += dt

                    post_hashes = _hash_packet(pkt)
                    mutated_keys = [k for k in pre_hashes if pre_hashes[k] != post_hashes[k]]
                    is_ndarray = type(paths) is np.ndarray
                    arr_copy = np.array(paths, copy=True) if is_ndarray else None

                    _send_msg(
                        stdout,
                        dict(
                            ok=True,
                            elapsed=dt,
                            is_ndarray=is_ndarray,
                            dtype=str(paths.dtype) if is_ndarray else type(paths).__name__,
                            paths=arr_copy,
                            mutated_keys=mutated_keys,
                            hook=dict(
                                batch_items=hook_state["batch_items"],
                                calls=hook_state["calls"],
                                all_eval=hook_state["all_eval"],
                                levels=sorted(hook_state["levels"]),
                            ),
                        ),
                    )
                elif cmd == "step":
                    y = msg["y"]
                    sym = msg["symbols"]
                    track_immut = bool(msg.get("track_immutability", False))
                    hy_pre = _hash_array(y)
                    hs_pre = _hash_array(sym)

                    t0 = time.perf_counter()
                    out = model.step(y, sym)
                    dt = time.perf_counter() - t0
                    cum_infer_sec += dt

                    input_mutated = (_hash_array(y) != hy_pre) or (_hash_array(sym) != hs_pre)

                    # Verify previously returned arrays were NOT mutated by this step() call
                    prev_mutated = False
                    if track_immut:
                        for ref_m, hm, ref_r, hr in prev_outputs:
                            if _hash_array(ref_m) != hm or _hash_array(ref_r) != hr:
                                prev_mutated = True
                                break

                    if not (isinstance(out, tuple) and len(out) == 2):
                        _send_msg(stdout, dict(ok=False, error=f"step() must return 2-tuple, got {type(out).__name__}"))
                        return
                    mass, risk = out
                    m_ok = type(mass) is np.ndarray
                    r_ok = type(risk) is np.ndarray
                    if track_immut and m_ok and r_ok:
                        prev_outputs.append((mass, _hash_array(mass), risk, _hash_array(risk)))

                    _send_msg(
                        stdout,
                        dict(
                            ok=True,
                            elapsed=dt,
                            m_is_ndarray=m_ok,
                            r_is_ndarray=r_ok,
                            m_dtype=str(mass.dtype) if m_ok else type(mass).__name__,
                            r_dtype=str(risk.dtype) if r_ok else type(risk).__name__,
                            mass=np.array(mass, copy=True) if m_ok else None,
                            risk=np.array(risk, copy=True) if r_ok else None,
                            input_mutated=input_mutated,
                            prev_mutated=prev_mutated,
                        ),
                    )
                else:
                    _send_msg(stdout, dict(ok=False, error=f"unknown cmd: {cmd}"))
                    return
            except Exception:
                _send_msg(stdout, dict(ok=False, error=traceback.format_exc()))
                return


if __name__ == "__main__":
    main()
