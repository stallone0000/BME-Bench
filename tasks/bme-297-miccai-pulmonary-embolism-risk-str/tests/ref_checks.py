"""Independent byte-integrity, stub-rejection, anti-monkey-patch, and clinical index checks."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import networkx as nx
import numpy as np


MARKER = b"# EXTEND BELOW\n"

EXPECTED_PIPELINE_SHA256 = "fd1498c0011c2196e1d84672650c22667fbfdbdb445a8190f0eb3cf4c12adcf2"
EXPECTED_VNG_PREFIX_LEN = 3886
EXPECTED_VNG_PREFIX_SHA256 = "2f4ffdfee41ef1a457ef9b44fb3fb237490a6907d7aeb76eea8b0d31e932a1b7"
EXPECTED_SCORES_PREFIX_LEN = 10385
EXPECTED_SCORES_PREFIX_SHA256 = "f63b1fed80276da8a090c92ca955d1272189a55d98e9d1890559fa9c216565ce"

STARTER_VNG_STUB = 'def register(case):\n    return np.zeros(len(case["level"]), dtype=int)\n'
STARTER_SCORES_STUB = 'def recover(case, shifts):\n    return np.zeros((len(shifts), 32))\n'


def _ast_norm(src: str) -> str:
    return ast.dump(ast.parse(src), include_attributes=False)


def check_workspace_integrity(workspace: Path) -> list[dict]:
    """Verify byte-for-byte fixed prefixes, unmodified pipeline.py, and non-stub extensions."""
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    # 1. pipeline.py byte-for-byte
    pipe_path = workspace / "pipeline.py"
    if not pipe_path.is_file():
        add("pipeline_exists", False, "pipeline.py missing")
    else:
        pipe_bytes = pipe_path.read_bytes()
        got = hashlib.sha256(pipe_bytes).hexdigest()
        add("pipeline_byte_integrity", got == EXPECTED_PIPELINE_SHA256,
            f"sha256={got[:12]} expected={EXPECTED_PIPELINE_SHA256[:12]}")

    # 2. vn_g.py prefix byte-for-byte + non-stub
    vng_path = workspace / "vn_g.py"
    if not vng_path.is_file():
        add("vng_exists", False, "vn_g.py missing")
    else:
        vng_bytes = vng_path.read_bytes()
        if MARKER not in vng_bytes:
            add("vng_prefix_integrity", False, "missing literal '# EXTEND BELOW\\n' marker")
            add("vng_non_stub", False, "missing marker")
        else:
            idx = vng_bytes.index(MARKER) + len(MARKER)
            pref = vng_bytes[:idx]
            suff = vng_bytes[idx:].decode("utf-8", errors="replace")
            got = hashlib.sha256(pref).hexdigest()
            ok_pref = (len(pref) == EXPECTED_VNG_PREFIX_LEN) and (got == EXPECTED_VNG_PREFIX_SHA256)
            add("vng_prefix_integrity", ok_pref,
                f"len={len(pref)}/{EXPECTED_VNG_PREFIX_LEN} sha256={got[:12]}")
            try:
                not_stub = _ast_norm(suff) != _ast_norm(STARTER_VNG_STUB) and len(suff.strip()) > 0
                add("vng_non_stub", not_stub, "extension modified" if not_stub else "unchanged starter stub")
            except SyntaxError as exc:
                add("vng_non_stub", False, f"SyntaxError in vn_g.py suffix: {exc}")

    # 3. scores.py prefix byte-for-byte + non-stub
    sc_path = workspace / "scores.py"
    if not sc_path.is_file():
        add("scores_exists", False, "scores.py missing")
    else:
        sc_bytes = sc_path.read_bytes()
        if MARKER not in sc_bytes:
            add("scores_prefix_integrity", False, "missing literal '# EXTEND BELOW\\n' marker")
            add("scores_non_stub", False, "missing marker")
        else:
            idx = sc_bytes.index(MARKER) + len(MARKER)
            pref = sc_bytes[:idx]
            suff = sc_bytes[idx:].decode("utf-8", errors="replace")
            got = hashlib.sha256(pref).hexdigest()
            ok_pref = (len(pref) == EXPECTED_SCORES_PREFIX_LEN) and (got == EXPECTED_SCORES_PREFIX_SHA256)
            add("scores_prefix_integrity", ok_pref,
                f"len={len(pref)}/{EXPECTED_SCORES_PREFIX_LEN} sha256={got[:12]}")
            try:
                not_stub = _ast_norm(suff) != _ast_norm(STARTER_SCORES_STUB) and len(suff.strip()) > 0
                add("scores_non_stub", not_stub, "extension modified" if not_stub else "unchanged starter stub")
            except SyntaxError as exc:
                add("scores_non_stub", False, f"SyntaxError in scores.py suffix: {exc}")

    return checks


def _exec_prefix_namespace(path: Path, full: bool = False) -> dict:
    raw = path.read_bytes()
    if full:
        src = raw.decode("utf-8")
    else:
        idx = raw.index(MARKER) + len(MARKER)
        src = raw[:idx].decode("utf-8")
    ns: dict = {}
    exec(compile(src, f"<ref:{path.name}>", "exec", dont_inherit=True), ns)
    return ns


def check_no_monkey_patching(workspace: Path, pipeline_mod, vng_mod, scores_mod) -> tuple[bool, str]:
    """Verify fixed upstream functions & pipeline driver were not monkey-patched in memory."""
    ref_vng = _exec_prefix_namespace(workspace / "vn_g.py", full=False)
    ref_sc = _exec_prefix_namespace(workspace / "scores.py", full=False)
    # Build ref_pipe with dummy vn_g/scores references only to compile code objects
    pipe_src = (workspace / "pipeline.py").read_bytes().decode("utf-8")
    ref_pipe: dict = {}
    exec(compile(pipe_src, "<ref:pipeline.py>", "exec", dont_inherit=True), ref_pipe)

    if getattr(pipeline_mod, "vn_g", None) is not vng_mod:
        return False, "pipeline.vn_g rebound"
    if getattr(pipeline_mod, "scores", None) is not scores_mod:
        return False, "pipeline.scores rebound"

    pairs = [
        ("pipeline.tree", pipeline_mod.tree, ref_pipe["tree"]),
        ("pipeline.prepare", pipeline_mod.prepare, ref_pipe["prepare"]),
        ("pipeline.align", pipeline_mod.align, ref_pipe["align"]),
        ("pipeline.solve", pipeline_mod.solve, ref_pipe["solve"]),
        ("pipeline.indices", pipeline_mod.indices, ref_pipe["indices"]),
        ("vn_g.networkx_line_graph", vng_mod.networkx_line_graph, ref_vng["networkx_line_graph"]),
        ("vn_g.to_dense_batch", vng_mod.to_dense_batch, ref_vng["to_dense_batch"]),
        ("vn_g.Fusion.forward", vng_mod.Fusion.forward, ref_vng["Fusion"].forward),
        ("scores.networkx_find_root", scores_mod.networkx_find_root, ref_sc["networkx_find_root"]),
        ("scores.qanadli", scores_mod.qanadli, ref_sc["qanadli"]),
        ("scores.mastora", scores_mod.mastora, ref_sc["mastora"]),
    ]
    for label, live_fn, ref_fn in pairs:
        if not callable(live_fn):
            return False, f"{label} not callable"
        c_live = getattr(live_fn, "__code__", None)
        c_ref = getattr(ref_fn, "__code__", None)
        if c_live is None or c_ref is None:
            return False, f"{label} missing __code__"
        if c_live.co_code != c_ref.co_code or c_live.co_names != c_ref.co_names:
            return False, f"{label} bytecode modified (monkey-patch detected)"

    if list(getattr(scores_mod, "DEGREE_THRESHOLDS", [])) != [1e-6, 0.25, 0.5, 0.75, 1]:
        return False, "scores.DEGREE_THRESHOLDS tampered"

    return True, "all fixed functions intact"


def independent_indices(parent: np.ndarray, level: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Independent reference calculation of (Q, C, P, G) strictly from CONTRACT.md."""
    e = len(level)
    peaks = np.max(field, axis=1)

    # Territorial Q: one value per segmental leaf
    leaves = np.flatnonzero(level == 4)
    q_sum = 0.0
    for leaf in leaves:
        # Walk from leaf up to trunk to get root-to-leaf path
        path = []
        cur = int(leaf)
        while cur != -1:
            path.append(cur)
            cur = int(parent[cur])
        path.reverse()
        chosen_peak = peaks[path[-1]]
        for node in path:
            if peaks[node] > 0.25:
                chosen_peak = peaks[node]
                break
        if chosen_peak >= 0.75:
            q_sum += 1.0
        elif chosen_peak >= 0.25:
            q_sum += 0.5
    Q = q_sum / len(leaves)

    # Anatomical C (levels 1-3), P (level 4), G (all)
    thresh = np.array([1e-6, 0.25, 0.50, 0.75, 1.00], dtype=np.float64)
    grades = np.sum(peaks[:, None] >= thresh[None, :], axis=1) / 5.0
    C = float(np.mean(grades[level <= 3]))
    P = float(np.mean(grades[level == 4]))
    G = float(np.mean(grades))
    return np.array([Q, C, P, G], dtype=np.float64)
