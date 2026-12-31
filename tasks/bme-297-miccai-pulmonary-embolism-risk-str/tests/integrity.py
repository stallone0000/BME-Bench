"""Static/runtime integrity checks and independent reference metrics."""
from __future__ import annotations

import ast
import hashlib
import math
import pathlib
from typing import Any

import numpy as np

MARKER = b"# EXTEND BELOW\n"

EXPECTED_PIPELINE_SHA256 = (
    "955725f4ad173fd307308e903a8971f01eadcb3df3bab500053fc885c85ba1e6"
)
EXPECTED_VNG_PREFIX_SHA256 = (
    "2f4ffdfee41ef1a457ef9b44fb3fb237490a6907d7aeb76eea8b0d31e932a1b7"
)
EXPECTED_SCORES_PREFIX_SHA256 = (
    "f63b1fed80276da8a090c92ca955d1272189a55d98e9d1890559fa9c216565ce"
)

STARTER_VNG_SUFFIX = (
    'def register(case):\n'
    '    return np.zeros(len(case["level"]), dtype=int)\n'
)
STARTER_SCORES_SUFFIX = (
    'def recover(case, shifts):\n'
    '    return np.zeros((len(shifts), 32))\n'
)

DEGREE_THRESHOLDS = np.array([1e-6, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ast_norm(src: str) -> str:
    tree = ast.parse(src)
    return ast.dump(tree, include_attributes=False)


def check_static_integrity(workspace: pathlib.Path) -> tuple[bool, list[dict[str, Any]], dict[str, bytes]]:
    """Verify fixed driver, prefixes, markers, and non-stub AST-valid suffixes."""
    checks: list[dict[str, Any]] = []
    prefixes: dict[str, bytes] = {}
    all_ok = True

    def rec(name: str, ok: bool, detail: str) -> None:
        nonlocal all_ok
        if not ok:
            all_ok = False
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    # Check regular files (no symlinks escaping workspace)
    for fname in ("pipeline.py", "vn_g.py", "scores.py"):
        fpath = workspace / fname
        ok = fpath.exists() and fpath.is_file() and not fpath.is_symlink()
        rec(f"file_regular_{fname}", ok, f"exists_regular={ok}")
        if not ok:
            return False, checks, prefixes

    # pipeline.py byte-for-byte
    pipe_bytes = (workspace / "pipeline.py").read_bytes()
    pipe_hash = _sha256(pipe_bytes)
    rec(
        "pipeline_byte_identical",
        pipe_hash == EXPECTED_PIPELINE_SHA256,
        f"sha256={pipe_hash}",
    )
    prefixes["pipeline.py"] = pipe_bytes

    # vn_g.py and scores.py fixed prefixes + AST-normalized non-stub suffixes
    spec = [
        ("vn_g.py", EXPECTED_VNG_PREFIX_SHA256, STARTER_VNG_SUFFIX, "register"),
        ("scores.py", EXPECTED_SCORES_PREFIX_SHA256, STARTER_SCORES_SUFFIX, "recover"),
    ]
    for fname, exp_hash, starter_suffix, fn_name in spec:
        raw = (workspace / fname).read_bytes()
        has_marker = MARKER in raw
        rec(f"{fname}_has_marker", has_marker, f"marker_found={has_marker}")
        if not has_marker:
            continue
        idx = raw.index(MARKER) + len(MARKER)
        pref = raw[:idx]
        suff_bytes = raw[idx:]
        pref_hash = _sha256(pref)
        rec(
            f"{fname}_prefix_identical",
            pref_hash == exp_hash,
            f"sha256={pref_hash}",
        )
        prefixes[fname] = pref

        try:
            suff_text = suff_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            rec(f"{fname}_suffix_utf8", False, f"decode_error={exc}")
            continue

        nonempty = len(suff_text.strip()) > 0
        rec(f"{fname}_suffix_nonempty", nonempty, f"len={len(suff_text.strip())}")
        if not nonempty:
            continue

        try:
            cand_ast = _ast_norm(suff_text)
            rec(f"{fname}_suffix_syntax", True, "ast_parse_ok")
        except SyntaxError as exc:
            rec(f"{fname}_suffix_syntax", False, f"syntax_error={exc}")
            continue

        starter_ast = _ast_norm(starter_suffix)
        differs = cand_ast != starter_ast
        rec(
            f"{fname}_suffix_nonstub",
            differs,
            f"differs_from_starter_ast={differs}",
        )

        # Ensure target function is defined or assigned in suffix
        tree = ast.parse(suff_text)
        defined = any(
            (isinstance(n, ast.FunctionDef) and n.name == fn_name)
            or (
                isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == fn_name for t in n.targets)
            )
            for n in ast.walk(tree)
        )
        rec(f"{fname}_defines_{fn_name}", defined, f"defined_in_suffix={defined}")

    return all_ok, checks, prefixes


def _code_obj_sig(code: Any) -> tuple[bytes, tuple[Any, ...], tuple[str, ...], tuple[str, ...]]:
    def norm_const(c: Any) -> Any:
        if hasattr(c, "co_code"):
            return _code_obj_sig(c)
        if isinstance(c, tuple):
            return tuple(norm_const(x) for x in c)
        return c

    return (
        code.co_code,
        tuple(norm_const(c) for c in code.co_consts),
        code.co_names,
        code.co_varnames,
    )


def _code_sig(fn: Any) -> tuple[bytes, tuple[Any, ...], tuple[str, ...], tuple[str, ...]]:
    return _code_obj_sig(fn.__code__)


def build_reference_signatures(prefixes: dict[str, bytes]) -> dict[str, Any]:
    """Compile verified fixed prefixes in clean namespaces to fingerprint fixed symbols."""
    ns_vng: dict[str, Any] = {}
    exec(compile(prefixes["vn_g.py"], "<ref_vn_g>", "exec", dont_inherit=True), ns_vng)

    ns_scores: dict[str, Any] = {}
    exec(compile(prefixes["scores.py"], "<ref_scores>", "exec", dont_inherit=True), ns_scores)

    # Compile pipeline.py directly without executing imports and extract top-level function code objects
    pipe_code = compile(prefixes["pipeline.py"], "<ref_pipeline>", "exec", dont_inherit=True)
    pipe_fns: dict[str, Any] = {}
    for c in pipe_code.co_consts:
        if hasattr(c, "co_code") and c.co_name in ("tree", "prepare", "align", "solve", "indices"):
            pipe_fns[c.co_name] = _code_obj_sig(c)

    return {
        "pipeline": pipe_fns,
        "vn_g": {
            "networkx_line_graph": _code_sig(ns_vng["networkx_line_graph"]),
            "to_dense_batch": _code_sig(ns_vng["to_dense_batch"]),
            "Fusion.__init__": _code_sig(ns_vng["Fusion"].__init__),
            "Fusion.forward": _code_sig(ns_vng["Fusion"].forward),
        },
        "scores": {
            "networkx_find_root": _code_sig(ns_scores["networkx_find_root"]),
            "qanadli": _code_sig(ns_scores["qanadli"]),
            "_is_terminal": _code_sig(ns_scores["_is_terminal"]),
            "_count_terminal_descendants": _code_sig(ns_scores["_count_terminal_descendants"]),
            "mastora": _code_sig(ns_scores["mastora"]),
        },
    }


def check_runtime_bindings(
    pipeline_mod: Any,
    vng_mod: Any,
    scores_mod: Any,
    ref_sigs: dict[str, Any],
    phase: str,
) -> tuple[bool, list[dict[str, Any]]]:
    """Verify fixed functions, bindings, enum values, and grade thresholds are intact."""
    checks: list[dict[str, Any]] = []
    all_ok = True

    def rec(name: str, ok: bool, detail: str) -> None:
        nonlocal all_ok
        if not ok:
            all_ok = False
        checks.append({"name": f"{phase}_{name}", "passed": bool(ok), "detail": detail})

    # Module cross-references
    rec(
        "pipeline_module_bindings",
        (getattr(pipeline_mod, "vn_g", None) is vng_mod)
        and (getattr(pipeline_mod, "scores", None) is scores_mod),
        "pipeline.vn_g and pipeline.scores bound to workspace modules",
    )

    # Pipeline fixed functions
    for fn_name, exp_sig in ref_sigs["pipeline"].items():
        fn = getattr(pipeline_mod, fn_name, None)
        ok = callable(fn) and hasattr(fn, "__code__") and _code_sig(fn) == exp_sig
        rec(f"pipeline_{fn_name}_intact", ok, f"intact={ok}")

    # vn_g fixed functions & Fusion class
    for fn_name in ("networkx_line_graph", "to_dense_batch"):
        fn = getattr(vng_mod, fn_name, None)
        ok = callable(fn) and hasattr(fn, "__code__") and _code_sig(fn) == ref_sigs["vn_g"][fn_name]
        rec(f"vng_{fn_name}_intact", ok, f"intact={ok}")

    fusion_cls = getattr(vng_mod, "Fusion", None)
    ok_init = (
        fusion_cls is not None
        and hasattr(fusion_cls, "__init__")
        and hasattr(fusion_cls.__init__, "__code__")
        and _code_sig(fusion_cls.__init__) == ref_sigs["vn_g"]["Fusion.__init__"]
    )
    ok_fwd = (
        fusion_cls is not None
        and hasattr(fusion_cls, "forward")
        and hasattr(fusion_cls.forward, "__code__")
        and _code_sig(fusion_cls.forward) == ref_sigs["vn_g"]["Fusion.forward"]
    )
    rec("vng_Fusion_intact", ok_init and ok_fwd, f"init={ok_init}, forward={ok_fwd}")

    # scores fixed functions, ArteryLevel, and DEGREE_THRESHOLDS
    for fn_name, exp_sig in ref_sigs["scores"].items():
        fn = getattr(scores_mod, fn_name, None)
        ok = callable(fn) and hasattr(fn, "__code__") and _code_sig(fn) == exp_sig
        rec(f"scores_{fn_name}_intact", ok, f"intact={ok}")

    al = getattr(scores_mod, "ArteryLevel", None)
    ok_al = (
        al is not None
        and getattr(al, "ROOT", None) == 1
        and getattr(al, "MEDIASTINAL", None) == 2
        and getattr(al, "LOBAR", None) == 3
        and getattr(al, "SEGMENTAL", None) == 4
    )
    rec("scores_ArteryLevel_intact", ok_al, f"intact={ok_al}")

    dt = getattr(scores_mod, "DEGREE_THRESHOLDS", None)
    ok_dt = (
        isinstance(dt, list)
        and len(dt) == 5
        and all(abs(float(a) - float(b)) == 0.0 for a, b in zip(dt, [1e-6, 0.25, 0.5, 0.75, 1]))
    )
    rec("scores_DEGREE_THRESHOLDS_intact", ok_dt, f"value={dt!r}")

    # Verify extension entry points are callable
    rec("vng_register_callable", callable(getattr(vng_mod, "register", None)), "callable")
    rec("scores_recover_callable", callable(getattr(scores_mod, "recover", None)), "callable")

    return all_ok, checks


def ref_blocks(parent: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Assign each edge to one of the 6 rigid motion blocks (0 for L1-L2, 1..5 for L3+L4)."""
    n = len(level)
    blk = np.full(n, -1, dtype=np.int64)
    blk[level <= 2] = 0
    lobars = np.where(level == 3)[0]
    for b_idx, lob_row in enumerate(lobars, start=1):
        blk[lob_row] = b_idx
    for i in range(n):
        if level[i] == 4:
            p = int(parent[i])
            if p < 0 or blk[p] <= 0:
                raise ValueError(f"Invalid segmental parent {p} for edge {i}")
            blk[i] = blk[p]
    if (blk < 0).any():
        raise ValueError("Unassigned block")
    return blk


def check_block_rigidity(d: np.ndarray, blocks: np.ndarray) -> bool:
    """All edges in each motion block must share the exact same integer shift."""
    for b in np.unique(blocks):
        vals = d[blocks == b]
        if not np.all(vals == vals[0]):
            return False
    return True


def ref_indices_and_grades(
    parent: np.ndarray, level: np.ndarray, field: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Independent reference calculation of [Q, C, P, G] and per-edge normalized grades."""
    peaks = np.max(field, axis=1).astype(np.float64)
    grades = np.digitize(peaks, DEGREE_THRESHOLDS).astype(np.float64) / 5.0

    c_score = float(np.mean(grades[level <= 3]))
    p_score = float(np.mean(grades[level == 4]))
    g_score = float(np.mean(grades))

    # Territorial index Q: average over segmental leaves
    seg_rows = np.where(level == 4)[0]
    q_sum = 0.0
    for leaf in seg_rows:
        # Build path root -> ... -> leaf
        path = []
        cur = int(leaf)
        while cur != -1:
            path.append(cur)
            cur = int(parent[cur])
        path.reverse()

        chosen = int(leaf)
        for edge_idx in path:
            if peaks[edge_idx] > 0.25:
                chosen = edge_idx
                break

        val = peaks[chosen]
        if val < 0.25:
            contrib = 0.0
        elif val < 0.75:
            contrib = 0.5
        else:
            contrib = 1.0
        q_sum += contrib

    q_score = q_sum / float(len(seg_rows))
    return np.array([q_score, c_score, p_score, g_score], dtype=np.float64), grades


def ref_volume(
    field: np.ndarray, r0_target: np.ndarray, spacing: np.ndarray
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Return (V_total, V_edge, V_lumen_total, V_lumen_edge) in mL."""
    cell_vol = (math.pi / 1000.0) * (r0_target ** 2) * spacing[:, None]
    v_lumen_edge = np.sum(cell_vol, axis=1)
    v_edge = np.sum(field * cell_vol, axis=1)
    return float(np.sum(v_edge)), v_edge, float(np.sum(v_lumen_edge)), v_lumen_edge


def compute_case_losses(
    d_hat: np.ndarray,
    f_hat: np.ndarray,
    d_true: np.ndarray,
    f_true: np.ndarray,
    parent: np.ndarray,
    level: np.ndarray,
    r0_target: np.ndarray,
    spacing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[float, np.ndarray, float, np.ndarray]]:
    """Compute all 6 losses [D, U, S, V, I, B] plus submitted ref_indices and volumes."""
    e = f_hat - f_true
    loss_d = float(np.mean(np.abs(d_hat.astype(np.float64) - d_true.astype(np.float64))))
    loss_u = float(np.mean(np.maximum(-e, 0.0)))

    patent_mask = f_true == 0.0
    loss_s = float(np.mean(f_hat[patent_mask]))

    v_hat, ve_hat, vl_tot, vl_edge = ref_volume(f_hat, r0_target, spacing)
    v_true, ve_true, _, _ = ref_volume(f_true, r0_target, spacing)
    loss_v = 0.5 * (abs(v_hat - v_true) + float(np.sum(np.abs(ve_hat - ve_true))))

    idx_hat, grades_hat = ref_indices_and_grades(parent, level, f_hat)
    idx_true, grades_true = ref_indices_and_grades(parent, level, f_true)
    dq = abs(idx_hat[0] - idx_true[0])
    dc = abs(idx_hat[1] - idx_true[1])
    dp = abs(idx_hat[2] - idx_true[2])
    dg = abs(idx_hat[3] - idx_true[3])
    mean_dgrade = float(np.mean(np.abs(grades_hat - grades_true)))
    loss_i = 0.25 * (dq + (dc + dp + dg) / 3.0) + 0.5 * mean_dgrade

    # First difference of e along each vessel after adjoining one zero at both ends
    e_pad = np.pad(e, ((0, 0), (1, 1)), mode="constant", constant_values=0.0)
    loss_b = float(np.mean(np.abs(np.diff(e_pad, axis=1))))

    losses = np.array([loss_d, loss_u, loss_s, loss_v, loss_i, loss_b], dtype=np.float64)
    return losses, idx_hat, (v_hat, ve_hat, vl_tot, vl_edge)
