"""Isolated persistent worker subprocess executing candidate Engine & Encoder_Model."""
import argparse
import os
import pickle
import struct
import sys
import traceback


def _read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_msg(fd):
    hdr = _read_exact(fd, 8)
    if hdr is None:
        return None
    (size,) = struct.unpack("<Q", hdr)
    payload = _read_exact(fd, size)
    if payload is None:
        return None
    return pickle.loads(payload)


def _send_msg(fd, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(data))
    view = memoryview(hdr + data)
    total = 0
    while total < len(view):
        written = os.write(fd, view[total:])
        total += written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    args = parser.parse_args()

    in_fd = args.in_fd
    out_fd = args.out_fd

    try:
        import core
        import interface

        # Track real instantiation of core.Decoder subclasses (anti-bypass)
        _orig_new = core.Decoder.__new__
        _counts = {"decoder_sub": 0, "decoder_base": 0}

        def _tracked_new(cls, *a, **kw):
            if cls is core.Decoder:
                _counts["decoder_base"] += 1
            elif issubclass(cls, core.Decoder):
                _counts["decoder_sub"] += 1
            return _orig_new(cls)

        core.Decoder.__new__ = staticmethod(_tracked_new)

        import Model
        import engine

        enc_cls = getattr(Model, "Encoder_Model", None)
        is_subclass = (
            isinstance(enc_cls, type)
            and issubclass(enc_cls, core.Decoder)
            and enc_cls is not core.Decoder
        )
        has_engine = isinstance(getattr(engine, "Engine", None), type)
        _send_msg(
            out_fd,
            {
                "ok": True,
                "event": "ready",
                "is_subclass": bool(is_subclass),
                "has_engine": bool(has_engine),
                "import_sub_count": _counts["decoder_sub"],
            },
        )
    except Exception:
        _send_msg(out_fd, {"ok": False, "event": "init_error", "error": traceback.format_exc()})
        return 1

    while True:
        msg = _recv_msg(in_fd)
        if msg is None or msg.get("cmd") == "shutdown":
            _send_msg(
                out_fd,
                {
                    "ok": True,
                    "event": "shutdown",
                    "decoder_sub_count": _counts["decoder_sub"],
                    "decoder_base_count": _counts["decoder_base"],
                },
            )
            return 0

        if msg.get("cmd") == "predict":
            before_sub = _counts["decoder_sub"]
            try:
                y = msg["y"].copy()
                tissue = msg["tissue"].copy()
                gain = msg["gain"].copy()
                sigma = msg["sigma"].copy()
                eng = engine.Engine()
                members = eng.predict_ensembles(y, tissue, gain, sigma)
                blocks = interface.pack(members, len(y))
                _send_msg(
                    out_fd,
                    {
                        "ok": True,
                        "blocks": blocks,
                        "call_sub_delta": _counts["decoder_sub"] - before_sub,
                        "total_sub_count": _counts["decoder_sub"],
                    },
                )
            except Exception:
                _send_msg(
                    out_fd,
                    {
                        "ok": False,
                        "error": traceback.format_exc(),
                        "total_sub_count": _counts["decoder_sub"],
                    },
                )


if __name__ == "__main__":
    sys.exit(main())
