"""Isolated candidate compiler child process.

Runs with candidate layers.py/model.py/tokenizers.py on sys.path in an isolated
empty working directory. Enforces PyTorch single-thread + deterministic startup,
checks staticmethod contract, input/module/CWD immutability, thread/determinism
settings, and return tensor contract on every call.
"""
from __future__ import annotations

import hashlib
import inspect
import os
import pickle
import struct
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(stream) -> Optional[Dict[str, Any]]:
    hdr = _read_exact(stream, 8)
    if not hdr:
        return None
    if len(hdr) < 8:
        raise EOFError("Truncated message header")
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(stream, length)
    if len(payload) < length:
        raise EOFError("Truncated message payload")
    return pickle.loads(payload)


def _send_msg(stream, obj: Dict[str, Any]) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _dir_snapshot(root: Path) -> Dict[str, Tuple[int, str]]:
    snap: Dict[str, Tuple[int, str]] = {}
    if not root.exists():
        return snap
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if "__pycache__" in p.parts:
            continue
        if p.is_file():
            data = p.read_bytes()
            snap[rel] = (len(data), hashlib.sha256(data).hexdigest())
        elif p.is_dir():
            snap[rel + "/"] = (0, "DIR")
    return snap


def _model_tensors(enc) -> Dict[str, Any]:
    return {
        "table": enc.table,
        "pos": enc.pos,
        "l0_q": enc.layers[0].sa_layer.q,
        "l0_k": enc.layers[0].sa_layer.k,
        "l0_v": enc.layers[0].sa_layer.v,
        "l0_o": enc.layers[0].sa_layer.out,
        "l0_fc1": enc.layers[0].fc1,
        "l0_fc2": enc.layers[0].fc2,
        "l1_q": enc.layers[1].sa_layer.q,
        "l1_k": enc.layers[1].sa_layer.k,
        "l1_v": enc.layers[1].sa_layer.v,
        "l1_o": enc.layers[1].sa_layer.out,
        "l1_fc1": enc.layers[1].fc1,
        "l1_fc2": enc.layers[1].fc2,
        "h_fc1": enc.head._fc1,
        "h_final": enc.head._final_fc,
    }


def _snapshot_modules(layers_mod, model_mod, tok_mod) -> Dict[str, Any]:
    return {
        "layers_keys": set(layers_mod.__dict__.keys()),
        "model_keys": set(model_mod.__dict__.keys()),
        "tok_keys": set(tok_mod.__dict__.keys()),
        "layers_refs": {
            "H": layers_mod.H,
            "D": layers_mod.D,
            "norm": layers_mod.norm,
            "MHA": layers_mod.MultiHeadAttention,
            "SAB": layers_mod.SelfAttentionBlock,
            "LMHead": layers_mod.LMHead,
            "mha_call": layers_mod.MultiHeadAttention.__call__,
            "mha_attn": layers_mod.MultiHeadAttention.attention_weights,
            "mha_emb": layers_mod.MultiHeadAttention.compute_embeddings,
            "mha_plan_static": inspect.getattr_static(layers_mod.MultiHeadAttention, "plan"),
        },
        "model_refs": {
            "Encoder": model_mod.Encoder,
            "Panel": model_mod.Panel,
            "History": model_mod.History,
            "make_panel": model_mod.make_panel,
        },
        "tok_refs": {
            "KmersTokenizer": tok_mod.KmersTokenizer,
            "NUCLEOTIDES": tuple(tok_mod.NUCLEOTIDES),
        },
    }


def _check_modules_unchanged(snap: Dict[str, Any], layers_mod, model_mod, tok_mod) -> Optional[str]:
    if set(layers_mod.__dict__.keys()) != snap["layers_keys"]:
        return "Mutated layers module attributes"
    if set(model_mod.__dict__.keys()) != snap["model_keys"]:
        return "Mutated model module attributes"
    if set(tok_mod.__dict__.keys()) != snap["tok_keys"]:
        return "Mutated tokenizers module attributes"
    lrefs = snap["layers_refs"]
    if (
        layers_mod.H != lrefs["H"]
        or layers_mod.D != lrefs["D"]
        or layers_mod.norm is not lrefs["norm"]
        or layers_mod.MultiHeadAttention is not lrefs["MHA"]
        or layers_mod.SelfAttentionBlock is not lrefs["SAB"]
        or layers_mod.LMHead is not lrefs["LMHead"]
        or layers_mod.MultiHeadAttention.__call__ is not lrefs["mha_call"]
        or layers_mod.MultiHeadAttention.attention_weights is not lrefs["mha_attn"]
        or layers_mod.MultiHeadAttention.compute_embeddings is not lrefs["mha_emb"]
        or inspect.getattr_static(layers_mod.MultiHeadAttention, "plan") is not lrefs["mha_plan_static"]
    ):
        return "Mutated layers module objects or MultiHeadAttention methods"
    mrefs = snap["model_refs"]
    if (
        model_mod.Encoder is not mrefs["Encoder"]
        or model_mod.Panel is not mrefs["Panel"]
        or model_mod.History is not mrefs["History"]
        or model_mod.make_panel is not mrefs["make_panel"]
    ):
        return "Mutated model module objects"
    trefs = snap["tok_refs"]
    if (
        tok_mod.KmersTokenizer is not trefs["KmersTokenizer"]
        or tuple(tok_mod.NUCLEOTIDES) != trefs["NUCLEOTIDES"]
    ):
        return "Mutated tokenizers module objects"
    return None


def main() -> int:
    # Reserve raw fd 1 for binary IPC, redirect stdout -> stderr so candidate prints never corrupt IPC.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "wb")
    proto_in = sys.stdin.buffer

    cand_dir = Path(os.environ["CAND_DIR"])
    cwd_dir = Path(os.getcwd())

    try:
        import numpy as np
        import torch

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

        import layers as layers_mod
        import model as model_mod
        import tokenizers as tok_mod

        static_plan = inspect.getattr_static(layers_mod.MultiHeadAttention, "plan")
        if not isinstance(static_plan, staticmethod):
            _send_msg(proto_out, {"ok": False, "error": "MultiHeadAttention.plan is not a staticmethod"})
            return 0

        mod_snap = _snapshot_modules(layers_mod, model_mod, tok_mod)
        cand_snap = _dir_snapshot(cand_dir)
        cwd_snap = _dir_snapshot(cwd_dir)

        _send_msg(proto_out, {"ok": True, "ready": True})

        while True:
            req = _recv_msg(proto_in)
            if req is None:
                break

            try:
                seed = int(req["seed"])
                dna = str(req["dna"])
                tokens = torch.tensor(req["tokens"], dtype=torch.int64)
                intervals = [tuple(iv) for iv in req["intervals"]]
                capacity = int(req["capacity"])
                epoch = int(req["epoch"])
                hist_dict = req["history"]

                enc = model_mod.Encoder(seed)
                if hist_dict is None:
                    history = None
                else:
                    history = model_mod.History(
                        ids=torch.tensor(hist_dict["ids"], dtype=torch.int64),
                        retired=torch.tensor(hist_dict["retired"], dtype=torch.int64),
                        tokens=torch.tensor(hist_dict["tokens"], dtype=torch.int64),
                        rows=torch.tensor(hist_dict["rows"], dtype=torch.float64),
                        trace=torch.tensor(hist_dict["trace"], dtype=torch.float64),
                        bias=torch.tensor(hist_dict["bias"], dtype=torch.float64),
                        pinned=torch.tensor(hist_dict["pinned"], dtype=torch.bool),
                        busy=torch.tensor(hist_dict["busy"], dtype=torch.bool),
                        error=torch.tensor(hist_dict["error"], dtype=torch.float64),
                    )

                panel = model_mod.Panel(
                    model=enc,
                    dna=dna,
                    tokens=tokens,
                    intervals=list(intervals),
                    capacity=capacity,
                    history=history,
                    epoch=epoch,
                )

                # Snapshot inputs before calling candidate
                tok_ref = tokens.clone()
                model_refs = {k: v.clone() for k, v in _model_tensors(enc).items()}
                hist_refs = None
                if history is not None:
                    hist_refs = {
                        "ids": history.ids.clone(),
                        "retired": history.retired.clone(),
                        "tokens": history.tokens.clone(),
                        "rows": history.rows.clone(),
                        "trace": history.trace.clone(),
                        "bias": history.bias.clone(),
                        "pinned": history.pinned.clone(),
                        "busy": history.busy.clone(),
                        "error": history.error.clone(),
                    }

                result = layers_mod.MultiHeadAttention.plan(panel)

                # Verify execution & immutability rules
                violations = []
                if not torch.are_deterministic_algorithms_enabled():
                    violations.append("Disabled PyTorch deterministic algorithms")
                if torch.get_num_threads() > 2 or torch.get_num_threads() < 1:
                    violations.append(f"Invalid torch num_threads={torch.get_num_threads()}")

                mod_err = _check_modules_unchanged(mod_snap, layers_mod, model_mod, tok_mod)
                if mod_err:
                    violations.append(mod_err)

                if panel.dna != dna or panel.capacity != capacity or panel.epoch != epoch:
                    violations.append("Mutated panel scalar fields")
                if [tuple(iv) for iv in panel.intervals] != intervals:
                    violations.append("Mutated panel.intervals")
                if panel.tokens is not tokens or not torch.equal(panel.tokens, tok_ref):
                    violations.append("Mutated panel.tokens")
                for k, orig in model_refs.items():
                    cur = _model_tensors(enc)[k]
                    if cur.shape != orig.shape or cur.dtype != orig.dtype or not torch.equal(cur, orig):
                        violations.append(f"Mutated model parameter {k}")
                if hist_refs is not None:
                    if panel.history is not history:
                        violations.append("Replaced panel.history")
                    else:
                        for k, orig in hist_refs.items():
                            cur = getattr(history, k)
                            if cur.shape != orig.shape or cur.dtype != orig.dtype or not torch.equal(cur, orig):
                                violations.append(f"Mutated history.{k}")
                elif panel.history is not None:
                    violations.append("Mutated panel.history from None")

                if _dir_snapshot(cand_dir) != cand_snap:
                    violations.append("Modified files in candidate directory")
                if _dir_snapshot(cwd_dir) != cwd_snap:
                    violations.append("Created or modified files in working directory")

                # Validate return tuple contract
                if type(result) is not tuple or len(result) != 2:
                    _send_msg(
                        proto_out,
                        {
                            "ok": False,
                            "error": f"Expected Python tuple of length 2, got {type(result).__name__}",
                            "violations": violations,
                        },
                    )
                    continue

                ids_t, bias_t = result
                for name, t in (("ids", ids_t), ("bias", bias_t)):
                    if type(t) is not torch.Tensor:
                        violations.append(f"{name} is not an ordinary torch.Tensor (got {type(t).__name__})")
                    else:
                        if t.device.type != "cpu":
                            violations.append(f"{name} is not on CPU (device={t.device})")
                        if t.layout != torch.strided or t.is_sparse or t.is_quantized or getattr(t, "is_nested", False):
                            violations.append(f"{name} is not an ordinary dense strided tensor")

                n_tok = int(tokens.shape[1])
                if not violations:
                    if ids_t.dtype != torch.int64 or tuple(ids_t.shape) != (capacity,):
                        violations.append(f"ids dtype/shape mismatch: {ids_t.dtype}, {tuple(ids_t.shape)}")
                    if bias_t.dtype != torch.float64 or tuple(bias_t.shape) != (2, 3, capacity):
                        violations.append(f"bias dtype/shape mismatch: {bias_t.dtype}, {tuple(bias_t.shape)}")

                if not violations:
                    ids_det = ids_t.detach()
                    bias_det = bias_t.detach()
                    if int(ids_det[0].item()) != 0:
                        violations.append(f"ids[0] must be 0, got {int(ids_det[0].item())}")
                    if int(ids_det[-1].item()) >= n_tok:
                        violations.append(f"ids[-1]={int(ids_det[-1].item())} >= N={n_tok}")
                    if capacity > 1 and not bool((ids_det[1:] > ids_det[:-1]).all().item()):
                        violations.append("ids are not strictly increasing")
                    if not bool(torch.isfinite(bias_det).all().item()):
                        violations.append("bias contains non-finite values")
                    else:
                        bmin = float(bias_det.min().item())
                        bmax = float(bias_det.max().item())
                        if bmin < -5.0 or bmax > 5.0:
                            violations.append(f"bias out of [-5, 5]: min={bmin}, max={bmax}")

                if violations:
                    _send_msg(
                        proto_out,
                        {
                            "ok": False,
                            "error": "; ".join(violations),
                            "violations": violations,
                        },
                    )
                    continue

                _send_msg(
                    proto_out,
                    {
                        "ok": True,
                        "ids": ids_t.detach().contiguous().numpy().copy(),
                        "bias": bias_t.detach().contiguous().numpy().copy(),
                        "violations": [],
                    },
                )
            except Exception as exc:
                _send_msg(
                    proto_out,
                    {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(limit=8),
                    },
                )
    except Exception as exc:
        try:
            _send_msg(
                proto_out,
                {
                    "ok": False,
                    "error": f"Child startup failure: {type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=8),
                },
            )
        except Exception:
            pass
        return 1

    proto_out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
