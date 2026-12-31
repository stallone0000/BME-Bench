#!/usr/bin/env python3
"""DGX Spark BME-Bench v1.0 Real-BME-Systems Pure Single-Task Multi-Shard Orchestrator.

Features:
- Pure single-task synthesis ONLY, strictly 100% 2025-2026 paper (paper.pdf + paper.txt) + verified official repo.
- Uses our 5 verified native ARM64 BME base images (`bmebench-base-{common,imaging-gpu,neuro-signal,physics-robotics,compbio-gpu}:arm64`).
- Strict deficit-first 10-theme load balancing across the 10 Official IEEE EMBC 2025 Themes (target 10 x 4 = 40 finalized tasks).
- Dedicated rPPG target governor (3-4 finalized rPPG tasks spread across compatible themes).
- Multi-account Codex concurrency (`zhousongtang` + `shiqilong` shards sharing `/data/shared/benchmarks/bme-bench/` via `labdata` group + `umask 0002` + `fcntl.flock`).
- Live host safety guardrails: `MemAvailable >= 20 GiB`, `DiskFree >= 300 GiB`, `docker_nets <= 24`, `gpu_harbor <= 2`, `load <= 110`.
- Auto-cleanup of temporary `bmebench-*` dev Docker images on terminal task states (never touches co-tenant NetBench assets).
- NEVER redeems any reset card; halts cleanly at `quota_stop_percent` (90%).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

os.umask(0o002)

BME_ROOT = Path("/data/shared/benchmarks/bme-bench")
TASKS_DIR = BME_ROOT / "tasks"
AUTH_DIR = BME_ROOT / "authoring"
EASY_POOL = BME_ROOT / "easy-pool"
SYNTH_DIR = BME_ROOT / "synth"
PROMPTS_DIR = SYNTH_DIR / "prompts"
LOGS_DIR = SYNTH_DIR / "logs"
STATE_PATH = SYNTH_DIR / "STATE.json"
STATE_LOCK_PATH = SYNTH_DIR / "STATE.lock"
LAUNCH_LOCK_PATH = SYNTH_DIR / "LAUNCH.lock"
STATUS_MD = SYNTH_DIR / "STATUS.md"
CONTROL_PATH = Path(os.environ.get("BME_CONTROL_PATH") or str(SYNTH_DIR / "CONTROL.json"))
SEEDS_PATH = SYNTH_DIR / "BME-SEEDS-QUEUE.json"
BATCH_ALLOC = AUTH_DIR / "BATCH-ALLOCATION.md"
PROGRESS_MD = BME_ROOT / "PROGRESS.md"
FINALIZED_JSONL = SYNTH_DIR / "BME-FINALIZED.jsonl"
EVOLUTION_JSONL = SYNTH_DIR / "BME-EVOLUTION-ARCHIVE.jsonl"
GATE_LEDGER_JSONL = SYNTH_DIR / "BME-GATE-LEDGER.jsonl"
ROLE_AUDIT_JSONL = SYNTH_DIR / "BME-ROLE-AUDIT.jsonl"
SKIPPED_JSONL = SYNTH_DIR / "BME-SKIPPED.jsonl"

QUOTA_HELPER = Path("/data/shared/benchmarks/dgx-synth-20261218-v10-realnet/reset_card_helper_v10.py")
CODEX_BIN = os.environ.get("BME_CODEX_BIN") or shutil.which("codex") or str(Path.home() / ".local/bin/codex")
AGY_BIN = os.environ.get("BME_AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")

BATCH_NAME = "bme-bench-v1-40"
START_TASK_NUM = 101
TERMINAL_STATES = ("FINALIZED", "READY_FOR_SOLVER_GATE", "BLOCKED", "FAILED", "SHELVED_THEME_FULL")

STACKS_5 = ("imaging-gpu", "neuro-signal", "physics-robotics", "compbio-gpu", "common")
THEMES_10 = [
    "T01_BSP", "T02_BIIP_TECH", "T03_MIC", "T05_CSB", "T06_CPS",
    "T07_NRE", "T08_BSWS", "T09_BRB", "T10_TDST", "T11_BHI",
]
THEME_NAMES = {
    "T01_BSP": "Theme 1: Biomedical Signal Processing",
    "T02_BIIP_TECH": "Theme 2: Biomedical Imaging Technology",
    "T03_MIC": "Theme 3: Medical Image Computing",
    "T05_CSB": "Theme 5: Systems, Computational and Synthetic Biology",
    "T06_CPS": "Theme 6: Cardiopulmonary Systems and Physiology-based Engineering",
    "T07_NRE": "Theme 7: Brain, Neural and Rehabilitation Engineering",
    "T08_BSWS": "Theme 8: Wearable Biomedical Sensors, Ubiquitous Computing, and Human-Machine Interfaces",
    "T09_BRB": "Theme 9: Robotics, Biomechanics, Assistive and Augmentative Technologies",
    "T10_TDST": "Theme 10: Therapeutic and Diagnostic Technologies",
    "T11_BHI": "Theme 11: Biomedical and Health Informatics and Clinical Decision Support Systems",
}

sys.path.insert(0, str(SYNTH_DIR))
import bme_harbor_gate as hlg

STOP_EVENT = threading.Event()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(shard: str, msg: str, **kw):
    print(json.dumps({"utc": utc_now(), "shard": shard, "msg": msg, **kw}, ensure_ascii=False), flush=True)


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text)
    try:
        os.chmod(tmp, 0o664)
    except Exception:
        pass
    tmp.replace(path)


def append_jsonl(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        fp.write(json.dumps(row, ensure_ascii=False) + "\n")
        fp.flush()
        fcntl.flock(fp, fcntl.LOCK_UN)
    try:
        os.chmod(path, 0o664)
    except Exception:
        pass


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(errors="ignore"))
    except Exception:
        return None


def pid_alive(pid: int | None) -> bool:
    if not isinstance(pid, int) or pid <= 1:
        return False
    return Path(f"/proc/{pid}").exists()


def read_mem_available_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return 64.0


def read_disk_free_gib() -> float:
    try:
        st = shutil.disk_usage(BME_ROOT)
        return st.free / (1024 ** 3)
    except Exception:
        return 500.0


def read_docker_network_count() -> int:
    try:
        out = subprocess.check_output(["docker", "network", "ls", "-q"], text=True, timeout=10)
        return len([x for x in out.splitlines() if x.strip()])
    except Exception:
        return 0


def cleanup_task_temp_docker(tid: str):
    """Safely remove ONLY this BME task's temporary dev/verify/harbor images (never touches NetBench or base images!)."""
    try:
        out = subprocess.check_output(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], text=True, timeout=15)
        to_rm = []
        tlow = tid.lower()
        tprefix = tlow[:28]
        for img in out.splitlines():
            low = img.strip().lower()
            if low.startswith("bmebench-base-"):
                continue
            if (low.startswith("bmebench-a-") or low.startswith("bmebench-b-")) and (tprefix in low):
                to_rm.append(img.strip())
            elif low.startswith(tprefix) and "__env-main" in low:
                to_rm.append(img.strip())
        if to_rm:
            subprocess.run(["docker", "rmi", "-f", *to_rm], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    except Exception:
        pass


def read_live_quota_api() -> dict:
    try:
        env = dict(os.environ)
        env["PATH"] = f"{Path(CODEX_BIN).parent}:{env.get('PATH', '')}"
        out = subprocess.check_output(
            ["python3", str(QUOTA_HELPER), "status"],
            env=env,
            text=True,
            timeout=25,
            stderr=subprocess.DEVNULL,
        )
        d = json.loads(out)
        if "used_percent" in d and d["used_percent"] is not None:
            return {
                "used_percent": float(d["used_percent"]),
                "remaining_percent": float(d.get("remaining_percent", 100 - d["used_percent"])),
                "resets_at": d.get("resets_at"),
                "checked_utc": d.get("checked_utc") or utc_now(),
                "source": "account_api",
            }
    except Exception:
        pass
    return {}


def read_control(default_w: int = 5) -> dict:
    d = read_json(CONTROL_PATH) or {}
    d.setdefault("codex_per_shard", default_w)
    d.setdefault("harbor_per_shard", default_w)
    d.setdefault("max_in_flight_tasks", 30)
    d.setdefault("target_finalized_total", 40)
    d.setdefault("subdomain_target", 4)
    d.setdefault("rppg_target_min", 3)
    d.setdefault("rppg_target_max", 4)
    d.setdefault("min_disk_free_gib", 300.0)
    d.setdefault("min_mem_available_gib", 20.0)
    d.setdefault("max_docker_networks", 24)
    d.setdefault("quota_stop_percent", 90.0)
    d.setdefault("max_repairs_per_round", 3)
    d.setdefault("max_harden_rounds", 2)
    d.setdefault("strict_no_solvable_finalize", True)
    d.setdefault("gate_model", "openai/gpt-6.2-sol")
    d.setdefault("gate_effort", "medium")
    return d


def load_prompts() -> dict[str, str]:
    return {
        "A_single": (PROMPTS_DIR / "A_single_bme.md").read_text(),
        "A_harden": (PROMPTS_DIR / "A_harden_bme.md").read_text(),
        "B_single": (PROMPTS_DIR / "B_single_bme.md").read_text(),
        "B_harbor_adapt": (PROMPTS_DIR / "B_harbor_adapt_bme.md").read_text(),
        "C_review": (PROMPTS_DIR / "C_review_bme.md").read_text(),
        "C_final": (PROMPTS_DIR / "C_final_bme.md").read_text(),
    }


def append_progress(msg: str):
    try:
        with (BME_ROOT / ".progress.lock").open("a+") as lfp:
            fcntl.flock(lfp, fcntl.LOCK_EX)
            with PROGRESS_MD.open("a") as fp:
                fp.write(f"- {utc_now()} | bme-v1 | {msg}\n")
            fcntl.flock(lfp, fcntl.LOCK_UN)
    except Exception:
        pass


def next_task_number_and_register(slug: str, sd: str) -> str:
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    lock_p = AUTH_DIR / ".batch-alloc.lock"
    with lock_p.open("a+") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        try:
            max_num = START_TASK_NUM - 1
            for d in list(TASKS_DIR.iterdir()) + list(AUTH_DIR.iterdir()):
                m = re.match(r"^bme-(\d+)-", d.name)
                if m:
                    n = int(m.group(1))
                    if n >= START_TASK_NUM and n > max_num:
                        max_num = n
            num = max_num + 1
            short_slug = re.sub(r"^bme\d+-", "", slug)[:34].strip("-")
            tid = f"bme-{num:03d}-{short_slug}"
            with BATCH_ALLOC.open("a") as fp:
                fp.write(f"| {tid} | {BATCH_NAME} | {sd} | bme-v1 pure single-task |\n")
            return tid
        finally:
            fcntl.flock(lfp, fcntl.LOCK_UN)


def backup_to_easy_pool(tid: str, rnd: int, task_obj: dict | None = None):
    src = TASKS_DIR / tid
    dst = EASY_POOL / f"{tid}__round-{rnd}"
    if src.exists() and not dst.exists():
        shutil.copytree(src, dst, symlinks=True)
    if dst.exists():
        meta_p = dst / "_evolution_meta.json"
        if not meta_p.exists():
            adir = AUTH_DIR / tid
            audit_dst = dst / "_authoring_audit"
            audit_dst.mkdir(exist_ok=True)
            for fn in ("C-REPORT.md", "C-STATUS.json", "B-REPORT.md", "B-STATUS.json", f"HARBOR-SOL62M-R{rnd}.json"):
                fp = adir / fn
                if fp.exists() and not (audit_dst / fn).exists():
                    try:
                        shutil.copy2(fp, audit_dst / fn)
                    except Exception:
                        pass
            t = task_obj or {}
            round_gates = [
                {k: v for k, v in g.items() if k != "solve_postmortem"}
                for g in t.get("gate_results", [])
                if g.get("round") == rnd
            ]
            meta = {
                "archived_utc": utc_now(),
                "task_id": tid,
                "round": rnd,
                "subdomain": t.get("subdomain"),
                "stack": t.get("stack"),
                "is_rppg": bool(t.get("is_rppg", False)),
                "repo_url": t.get("repo_url"),
                "title": t.get("title"),
                "venue": t.get("venue"),
                "pub_year": t.get("pub_year"),
                "c_score": t.get("c_score"),
                "harbor_preflight": t.get("harbor_preflight"),
                "round_gate_results": round_gates,
                "snapshot_path": str(dst),
            }
            atomic_write(meta_p, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
            append_jsonl(EVOLUTION_JSONL, meta)


def init_state_if_needed() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    seeds_doc = json.loads(SEEDS_PATH.read_text())
    st = {
        "version": "bme-v1",
        "created_utc": utc_now(),
        "updated_utc": utc_now(),
        "quota_exhausted": False,
        "target_complete": False,
        "consecutive_quota_hits": 0,
        "backoff_until_epoch": 0.0,
        "quota_info": read_live_quota_api(),
        "account_quotas": {},
        "seed_queue": seeds_doc["seeds"],
        "used_seed_slugs": [],
        "active_codex": {},
        "active_harbor": {},
        "completed_roles": {},
        "finalized_by_sd": {sd: 0 for sd in THEMES_10},
        "finalized_by_stack": {sk: 0 for sk in STACKS_5},
        "tasks": {},
    }
    atomic_write(STATE_PATH, json.dumps(st, ensure_ascii=False, indent=2) + "\n")
    return st


@contextmanager
def locked_state():
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    with STATE_LOCK_PATH.open("a+") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        try:
            st = init_state_if_needed()
            for tid, a in list(st.get("active_codex", {}).items()):
                if not pid_alive(a.get("pid")):
                    st["active_codex"].pop(tid, None)
                    t = st["tasks"].get(tid)
                    if t and str(t.get("state", "")).startswith("RUNNING_"):
                        t["state"] = t.get("prev_pending_state", t["state"].replace("RUNNING_", ""))
            for skey, a in list(st.get("active_harbor", {}).items()):
                if not pid_alive(a.get("pid")):
                    st["active_harbor"].pop(skey, None)
                    t = st["tasks"].get(a.get("task_id", ""))
                    if t and t.get("state") == "RUNNING_HARBOR_PREFLIGHT":
                        t["state"] = "PENDING_HARBOR_PREFLIGHT"
            yield st
            st["updated_utc"] = utc_now()
            atomic_write(STATE_PATH, json.dumps(st, ensure_ascii=False, indent=2) + "\n")
            write_status_md(st)
        finally:
            fcntl.flock(lfp, fcntl.LOCK_UN)


def count_finalized(st: dict) -> int:
    return sum(1 for t in st["tasks"].values() if t.get("state") == "FINALIZED")


def count_in_flight(st: dict) -> int:
    return sum(1 for t in st["tasks"].values() if t.get("state") not in TERMINAL_STATES)


def finalized_counts_by_theme(st: dict) -> dict[str, int]:
    counts = {sd: 0 for sd in THEMES_10}
    for t in st["tasks"].values():
        if t.get("state") == "FINALIZED":
            sd = t.get("subdomain", "")
            if sd in counts:
                counts[sd] += 1
    return counts


def is_target_complete(st: dict, ctrl: dict) -> bool:
    tgt = int(ctrl.get("target_finalized_total", 40))
    sd_tgt = int(ctrl.get("subdomain_target", 4))
    if count_finalized(st) < tgt:
        return False
    fin_sd = finalized_counts_by_theme(st)
    return all(fin_sd[sd] >= sd_tgt for sd in THEMES_10)


def write_status_md(st: dict):
    ctrl = read_control()
    mem_gib = round(read_mem_available_gib(), 1)
    disk_gib = round(read_disk_free_gib(), 1)
    load1, load5, _ = os.getloadavg()
    fin = count_finalized(st)
    inf = count_in_flight(st)
    blk = sum(1 for t in st["tasks"].values() if t.get("state") == "BLOCKED")
    fld = sum(1 for t in st["tasks"].values() if t.get("state") == "FAILED")
    rppg_fin = sum(1 for t in st["tasks"].values() if t.get("is_rppg") and t.get("state") == "FINALIZED")
    rppg_inf = sum(1 for t in st["tasks"].values() if t.get("is_rppg") and t.get("state") not in TERMINAL_STATES)
    rem_seeds = sum(1 for s in st["seed_queue"] if s["slug"] not in set(st["used_seed_slugs"]))
    ac = st.get("active_codex", {})
    ah = st.get("active_harbor", {})
    acc_qs = st.get("account_quotas") or {}
    q = st.get("quota_info") or {}
    banner = (
        "TARGET COMPLETE" if st.get("target_complete") else
        ("CODEX QUOTA STOPPED" if st.get("quota_exhausted") else f"RUNNING ({ctrl.get('phase')})")
    )
    acc_q_summary = " | ".join(
        f"`{k}`: {v.get('used_percent')}% used (rem {v.get('remaining_percent')}%, cap {v.get('max_used_pct', 90)}%)"
        for k, v in sorted(acc_qs.items())
    ) if acc_qs else f"已用 `{q.get('used_percent')}%` (余 `{q.get('remaining_percent')}%`)"
    sd_tgt = int(ctrl.get("subdomain_target", 10))
    tgt_total = int(ctrl.get("target_finalized_total", 100))
    lines = [
        f"# DGX Spark BME-Bench 并行合成实时看板 ({utc_now()})",
        "",
        f"- **状态**: {banner}",
        f"- **进度**: 已定稿 **`{fin} / {tgt_total}`** | 在途 **`{inf}`** | 跳过/阻塞 `{blk}` | 失败 `{fld}` | 剩余候选种子 `{rem_seeds}`",
        f"- **rPPG 进度**: 已定稿 **`{rppg_fin}`** | 在途 **`{rppg_inf}`** (上限 `{ctrl.get('rppg_target_max', 7)}` 道分散在适配主题)",
        f"- **并发**: 在跑合成 (`A/B/C`) **`{len(ac)}`** | 在跑 Harbor (`preflight` / `gpt-6.2-sol medium`) **`{len(ah)}`**",
        f"- **Codex 账号额度**: {acc_q_summary}",
        f"- **宿主机水位**: `MemAvailable = {mem_gib} GiB`, `DiskFree = {disk_gib} GiB`, `load = {load1:.2f}/{load5:.2f}`",
        f"- **已完成角色计数**: `{st.get('completed_roles', {})}`",
        "",
        f"## 按 10 个 IEEE EMBC 2025 官方主题均衡统计（目标每主题 {sd_tgt} 题，锁步均衡）",
        "| Theme | 定稿 | 在途 | 暂存可续 | 跳过/阻塞 | 队列余量 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    used_s = set(st["used_seed_slugs"])
    for sd in THEMES_10:
        f_s = sum(1 for t in st["tasks"].values() if t["subdomain"] == sd and t["state"] == "FINALIZED")
        i_s = sum(1 for t in st["tasks"].values() if t["subdomain"] == sd and t["state"] not in TERMINAL_STATES)
        sh_s = sum(1 for t in st["tasks"].values() if t["subdomain"] == sd and t["state"] == "SHELVED_THEME_FULL" and t.get("resume_state"))
        b_s = sum(1 for t in st["tasks"].values() if t["subdomain"] == sd and t["state"] in ("BLOCKED", "FAILED"))
        r_s = sum(1 for s in st["seed_queue"] if s["subdomain"] == sd and s["slug"] not in used_s)
        lines.append(f"| `{sd}` | {f_s} | {i_s} | {sh_s} | {b_s} | {r_s} |")
    lines += ["", "## 当前在途与定稿任务明细"]
    for tid, t in sorted(st["tasks"].items()):
        rtag = " [rPPG]" if t.get("is_rppg") else ""
        lines.append(
            f"- `{tid}`{rtag} [`{t['stack']}` / `{t['subdomain']}`] state=`{t['state']}` r=`{t['round']}` "
            f"c=`{t.get('c_score')}` {t.get('venue')} {t.get('pub_year')} repo=`{t.get('repo_url')}`"
        )
    atomic_write(STATUS_MD, "\n".join(lines) + "\n")


def unshelve_next_task(st: dict, ctrl: dict, only_backend: str = "") -> tuple[dict, str] | None:
    """Wake up the highest-priority SHELVED_THEME_FULL task in a deficit-eligible theme before pulling a brand-new seed."""
    inf = count_in_flight(st)
    sd_tgt = int(ctrl.get("subdomain_target", 10))
    max_inf = int(ctrl.get("max_in_flight_tasks", 38))
    max_lead = int(ctrl.get("max_theme_lead_finalized", 1))
    max_band = int(ctrl.get("max_theme_inflight_band", 4))
    if inf >= max_inf:
        return None

    fin_sd = finalized_counts_by_theme(st)
    inf_sd = {sd: 0 for sd in THEMES_10}
    for t in st["tasks"].values():
        sd = t.get("subdomain", "")
        if t.get("state") not in TERMINAL_STATES and sd in inf_sd:
            inf_sd[sd] += 1
    min_fin = min(fin_sd.values())

    stage_rank = {
        "PENDING_C_FINAL": 0,
        "PENDING_SOL_GATE": 1,
        "PENDING_HARBOR_PREFLIGHT": 2,
        "PENDING_C": 3,
        "PENDING_B_REPAIR": 4,
        "PENDING_B": 5,
        "PENDING_A_REPAIR": 6,
        "PENDING_A_HARDEN": 7,
        "PENDING_B_HARBOR_ADAPT": 8,
    }
    cands = []
    for t in st["tasks"].values():
        if t.get("state") != "SHELVED_THEME_FULL":
            continue
        rs = t.get("resume_state")
        if not rs:
            continue
        sd = t.get("subdomain", "")
        if fin_sd.get(sd, 0) >= sd_tgt:
            continue
        if fin_sd.get(sd, 0) > min_fin + max_lead:
            continue
        if (fin_sd.get(sd, 0) + inf_sd.get(sd, 0)) >= min(sd_tgt + 2, min_fin + max_band):
            continue
        if only_backend == "agy":
            if not rs.startswith(("PENDING_B", "PENDING_C")):
                continue
        elif only_backend == "codex":
            if not rs.startswith("PENDING_A"):
                continue
        cands.append((
            fin_sd[sd] + inf_sd[sd],
            fin_sd[sd],
            stage_rank.get(rs, 9),
            t.get("created_utc", ""),
            t,
            rs,
        ))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    _, _, _, _, chosen, rs = cands[0]
    chosen["state"] = rs
    chosen.pop("resume_state", None)
    chosen["updated_utc"] = utc_now()
    append_progress(f"unshelve {chosen['task_id']} [{chosen['stack']}/{chosen['subdomain']}] -> {rs}")
    return chosen, rs


def allocate_next_seed(st: dict, ctrl: dict) -> dict | None:
    fin = count_finalized(st)
    inf = count_in_flight(st)
    tgt = int(ctrl.get("target_finalized_total", 100))
    sd_tgt = int(ctrl.get("subdomain_target", 10))
    max_inf = int(ctrl.get("max_in_flight_tasks", 38))
    max_lead = int(ctrl.get("max_theme_lead_finalized", 1))
    max_band = int(ctrl.get("max_theme_inflight_band", 4))
    rppg_min = int(ctrl.get("rppg_target_min", 4))
    rppg_max = int(ctrl.get("rppg_target_max", 7))

    if is_target_complete(st, ctrl):
        st["target_complete"] = True
        return None
    if inf >= max_inf or (fin + inf) >= tgt + 14:
        return None
    used = set(st["used_seed_slugs"])
    unused = [s for s in st["seed_queue"] if s["slug"] not in used]
    if not unused:
        return None

    fin_sd = {sd: 0 for sd in THEMES_10}
    inf_sd = {sd: 0 for sd in THEMES_10}
    rppg_fin = 0
    rppg_inf = 0
    rppg_themes_active: set[str] = set()
    for t in st["tasks"].values():
        sd = t.get("subdomain", "")
        st_name = t.get("state", "")
        if st_name in ("FINALIZED", "READY_FOR_SOLVER_GATE"):
            if sd in fin_sd:
                fin_sd[sd] += 1
            if t.get("is_rppg"):
                rppg_fin += 1
                rppg_themes_active.add(sd)
        elif st_name not in TERMINAL_STATES:
            if sd in inf_sd:
                inf_sd[sd] += 1
            if t.get("is_rppg"):
                rppg_inf += 1
                rppg_themes_active.add(sd)

    min_fin = min(fin_sd.values())
    shelved_themes = {
        t.get("subdomain", "")
        for t in st["tasks"].values()
        if t.get("state") == "SHELVED_THEME_FULL" and t.get("resume_state")
    }
    # STRICT 10-theme lockstep deficit-first cap: keep all 10 themes rising together,
    # and prefer waking shelved half-finished tasks in a theme before pulling fresh seeds!
    eligible_themes = {
        sd for sd in THEMES_10
        if sd not in shelved_themes
        and fin_sd[sd] < sd_tgt
        and fin_sd[sd] <= min_fin + max_lead
        and (fin_sd[sd] + inf_sd[sd]) < min(sd_tgt + 2, min_fin + max_band)
    }
    pool = [s for s in unused if s["subdomain"] in eligible_themes]
    if not pool:
        return None

    # Enforce rPPG ceiling (max 4 across all 40 tasks!)
    if (rppg_fin + rppg_inf) >= rppg_max:
        non_rppg = [s for s in pool if not s.get("is_rppg")]
        if non_rppg:
            pool = non_rppg

    need_more_rppg = (rppg_fin + rppg_inf) < rppg_min

    # Sort strictly by:
    # 1) Theme deficit (fin + inf) ascending -> STRICT 10-theme round-robin balance!
    # 2) Theme finalized count ascending
    # 3) If we still need rPPG and this seed is rPPG in a theme without an rPPG yet -> prioritize!
    # 4) Seed priority rank (5/5 first, then queue order)
    pool.sort(key=lambda s: (
        fin_sd[s["subdomain"]] + inf_sd[s["subdomain"]],
        fin_sd[s["subdomain"]],
        0 if (need_more_rppg and s.get("is_rppg") and s["subdomain"] not in rppg_themes_active) else 1,
        int(s.get("priority_tier", 2)),
        int(s.get("queue_rank", 99999)),
    ))
    chosen = pool[0]

    tid = next_task_number_and_register(chosen["slug"], chosen["subdomain"])
    adir = AUTH_DIR / tid
    adir.mkdir(parents=True, exist_ok=True)
    seed_spec = {
        "task_id": tid,
        "origin": "bme_v1_pure_single_task",
        "batch": BATCH_NAME,
        **chosen,
        "created_utc": utc_now(),
    }
    atomic_write(adir / "seed_spec.json", json.dumps(seed_spec, ensure_ascii=False, indent=2) + "\n")
    st["used_seed_slugs"].append(chosen["slug"])
    t = {
        "task_id": tid,
        "slug": chosen["slug"],
        "subdomain": chosen["subdomain"],
        "stack": chosen["stack"],
        "stack_label": chosen["stack_label"],
        "base_image": chosen["base_image"],
        "compose_template": chosen.get("compose_template", ""),
        "needs_gpu": bool(chosen.get("needs_gpu", False)),
        "is_rppg": bool(chosen.get("is_rppg", False)),
        "repo_url": chosen["repo_url"],
        "title": chosen["title"],
        "venue": chosen["venue"],
        "pub_year": chosen["pub_year"],
        "state": "PENDING_A_NEW",
        "round": 0,
        "attempts": 0,
        "a_repairs": 0,
        "b_repairs": 0,
        "harbor_adapt_tries": 0,
        "gate_results": [],
        "harbor_error": "",
        "created_utc": utc_now(),
        "updated_utc": utc_now(),
    }
    st["tasks"][tid] = t
    append_progress(f"claim {tid} [{chosen['stack']}/{chosen['subdomain']}] ({chosen['venue']} {chosen['pub_year']}) repo={chosen['repo_url']}")
    return t


def count_host_gpu_containers() -> int:
    try:
        ids = subprocess.check_output(["docker", "ps", "-q"], timeout=10, text=True).split()
        if not ids:
            return 0
        out = subprocess.check_output(
            ["docker", "inspect", "--format", "{{json .HostConfig.DeviceRequests}}", *ids],
            timeout=10,
            text=True,
        )
        return sum(1 for ln in out.splitlines() if ln.strip() not in ("", "null", "[]"))
    except Exception:
        return 0


def pick_codex_job(st: dict, ctrl: dict, only_backend: str = "") -> tuple[dict, str] | None:
    codex_states = (
        "PENDING_C_FINAL",
        "PENDING_C",
        "PENDING_B_REPAIR",
        "PENDING_B",
        "PENDING_A_HARDEN",
        "PENDING_A_REPAIR",
        "PENDING_B_HARBOR_ADAPT",
        "PENDING_A_NEW",
    )
    ac = st["active_codex"]
    only_ids = set(ctrl.get("only_task_ids") or [])
    sd_tgt = int(ctrl.get("subdomain_target", 10))
    max_lead = int(ctrl.get("max_theme_lead_finalized", 1))
    fin_sd = finalized_counts_by_theme(st)
    min_fin = min(fin_sd.values())
    cands = []
    for t in st["tasks"].values():
        if t["state"] not in codex_states or t["task_id"] in ac:
            continue
        if only_ids and t["task_id"] not in only_ids:
            continue
        if (not only_ids) and fin_sd.get(t.get("subdomain", ""), 0) >= sd_tgt:
            t["resume_state"] = t["state"]
            t["state"] = "SHELVED_THEME_FULL"
            t["updated_utc"] = utc_now()
            continue
        mcfg = model_config_for_state(ctrl, t["state"])
        job_backend = mcfg.get("backend", "codex")
        if only_backend and job_backend != only_backend:
            continue
        # Lockstep throttle: defer new Role A work for a theme already >= 2 ahead of the lagging theme
        if (not only_ids) and t["state"].startswith("PENDING_A") and fin_sd.get(t.get("subdomain", ""), 0) >= min_fin + max_lead + 1:
            continue
        cands.append(t)
    if cands:
        prio = {s: i for i, s in enumerate(codex_states)}
        cands.sort(key=lambda t: (
            0 if t["state"] == "PENDING_C_FINAL" else 1,
            fin_sd.get(t.get("subdomain", ""), 0),
            prio[t["state"]],
            t["created_utc"],
        ))
        return cands[0], cands[0]["state"]
    if only_ids or not ctrl.get("allow_new_tasks", True):
        return None
    # First try waking up an eligible SHELVED_THEME_FULL task matching this shard's backend
    woke = unshelve_next_task(st, ctrl, only_backend=only_backend)
    if woke is not None:
        wt, wrs = woke
        if wrs in codex_states:
            return wt, wrs
        # If it woke into a Harbor state (PREFLIGHT/SOL_GATE), let harbor shards pick it up and try next loop
        return None
    if only_backend == "agy":
        return None
    new_t = allocate_next_seed(st, ctrl)
    return (new_t, "PENDING_A_NEW") if new_t is not None else None


def pick_harbor_job(st: dict, ctrl: dict, self_used_pct: float | None = None, self_max_used_pct: float | None = None, only_mode: str = "") -> tuple[dict, str, int] | None:
    ah = st["active_harbor"]
    only_ids = set(ctrl.get("only_task_ids") or [])
    max_gpu_h = int(ctrl.get("max_concurrent_gpu_harbor", 2))
    max_host_gpu = int(ctrl.get("max_host_gpu_containers", 4))
    cur_gpu_h = sum(1 for v in ah.values() if v.get("needs_gpu"))
    host_gpu = count_host_gpu_containers() if max_host_gpu > 0 else 0
    self_quota_only = os.environ.get("SHARD_SELF_QUOTA_ONLY") == "1"
    if only_mode == "preflight":
        allow_sol_gate = False
    elif self_quota_only:
        codex_used = float(self_used_pct if self_used_pct is not None else 0.0)
        codex_gate_cap = float(self_max_used_pct if self_max_used_pct is not None else 90.0)
        allow_sol_gate = codex_used < codex_gate_cap
    else:
        codex_q = st.get("quota_info") or {}
        codex_used = float(codex_q.get("used_percent") or 0.0)
        codex_gate_cap = float(ctrl.get("codex_gate_max_used_pct", 90.0))
        allow_sol_gate = (not st.get("quota_exhausted")) and (codex_used < codex_gate_cap)

    cands = []
    sd_tgt = int(ctrl.get("subdomain_target", 10))
    fin_sd = finalized_counts_by_theme(st)
    for t in st["tasks"].values():
        tid = t["task_id"]
        if only_ids and tid not in only_ids:
            continue
        if (not only_ids) and t["state"] in ("PENDING_HARBOR_PREFLIGHT", "PENDING_SOL_GATE") and fin_sd.get(t.get("subdomain", ""), 0) >= sd_tgt:
            if not any(k.startswith(f"{tid}#") for k in ah):
                t["resume_state"] = t["state"]
                t["state"] = "SHELVED_THEME_FULL"
                t["updated_utc"] = utc_now()
            continue
        if t.get("needs_gpu") and (cur_gpu_h >= max_gpu_h or (max_host_gpu > 0 and host_gpu >= max_host_gpu)):
            continue
        if t["state"] == "PENDING_HARBOR_PREFLIGHT" and only_mode in ("", "preflight"):
            if not any(k.startswith(f"{tid}#preflight#") for k in ah):
                cands.append((0, fin_sd.get(t.get("subdomain", ""), 0), t["created_utc"], t, "preflight", 0))
        elif t["state"] == "PENDING_SOL_GATE" and only_mode in ("", "sol62m"):
            if not allow_sol_gate:
                continue
            rnd = t["round"]
            done_valid = [x for x in t["gate_results"] if x.get("round") == rnd and x.get("valid_execution") and not x.get("invalidated_by_c_final")]
            running_for_t = sum(1 for k in ah if k.startswith(f"{tid}#sol62m#r{rnd}#"))
            used_cnt = sum(1 for x in t["gate_results"] if x.get("round") == rnd and not x.get("invalidated_by_c_final")) + running_for_t
            if len(done_valid) + running_for_t < 1 and used_cnt < 3:
                cands.append((1, fin_sd.get(t.get("subdomain", ""), 0), t["created_utc"], t, "sol62m", used_cnt + 1))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    _, _, _, t, mode, idx = cands[0]
    return t, mode, idx


def role_family_for_state(st_name: str) -> str:
    if st_name.startswith("PENDING_A"):
        return "A"
    if st_name.startswith("PENDING_B"):
        return "B"
    if st_name.startswith("PENDING_C"):
        return "C"
    raise ValueError(f"Unknown codex state: {st_name}")


def model_config_for_state(ctrl: dict, st_name: str) -> dict:
    models = ctrl.get("models") or {}
    state_key = st_name.replace("PENDING_", "")
    if state_key in models:
        return models[state_key]
    return models.get(role_family_for_state(st_name), {"model": "gpt-6.3-astra", "effort": "high"})


def build_prompt(prompts: dict[str, str], t: dict, st: str) -> tuple[str, str]:
    tid = t["task_id"]
    adir = AUTH_DIR / tid

    def fill(txt: str) -> str:
        return (
            txt.replace("{TASK_ID}", tid)
               .replace("{SUBDOMAIN}", t["subdomain"])
               .replace("{THEME_NAME}", THEME_NAMES.get(t["subdomain"], t["subdomain"]))
               .replace("{STACK}", t["stack"])
               .replace("{STACK_LABEL}", t.get("stack_label", ""))
               .replace("{BASE_IMAGE}", t.get("base_image", ""))
               .replace("{COMPOSE_TEMPLATE}", t.get("compose_template", "") or "(none needed — CPU-only task)")
        )

    if st == "PENDING_A_NEW":
        return "A-new", fill(prompts["A_single"])
    if st == "PENDING_A_REPAIR":
        c_rep = (adir / "C-REPORT.md").read_text(errors="ignore")[:4500] if (adir / "C-REPORT.md").exists() else ""
        b_stat = (adir / "B-STATUS.json").read_text(errors="ignore")[:4500] if (adir / "B-STATUS.json").exists() else ""
        b_rep = (adir / "B-REPORT.md").read_text(errors="ignore")[:8000] if (adir / "B-REPORT.md").exists() else ""
        return "A-repair", (
            f"Role A Repair for BME-Bench Pure Single-Task `{tid}` (`{t['stack']}` / `{t['subdomain']}`).\n"
            f"Fix EVERY defect below cleanly in ONE thorough pass while preserving authentic real-BME-systems execution, `15%–24%` honest oracle headroom on unseen seeds, and Day-1 anonymity. Verify inside Docker and write `A-STATUS.json` (`ready_for_b`).\n\n"
            f"## Defect Context\n{c_rep}\n\n### B-STATUS.json\n{b_stat}\n\n### B-REPORT.md\n{b_rep}\n\n" + fill(prompts["A_single"])
        )
    if st == "PENDING_A_HARDEN":
        rnd = t["round"]
        prev_res = [x for x in t["gate_results"] if x.get("round") == rnd - 1]
        postmortems = [x.get("solve_postmortem", "") for x in prev_res if x.get("solve_postmortem")]
        summary_blob = json.dumps([{k: v for k, v in x.items() if k != "solve_postmortem"} for x in prev_res], ensure_ascii=False, indent=2)[:1800]
        if postmortems:
            summary_blob += "\n\n### Winning Solver Trajectory Post-Mortem\n" + postmortems[0][:3000]
        return f"A-harden-r{rnd}", (
            fill(prompts["A_harden"])
            .replace("{ROUND_NUM}", str(rnd))
            .replace("{PREV_ROUND}", str(rnd - 1))
            .replace("{GATE_MODEL_LABEL}", "gpt-6.2-sol medium (1 attempt)")
            .replace("{LUNA_SUMMARY}", summary_blob)
        )
    if st in ("PENDING_B", "PENDING_B_REPAIR"):
        extra = ""
        if st == "PENDING_B_REPAIR" and (adir / "C-REPORT.md").exists():
            extra = "\n\n## Role C Repair Context\n" + (adir / "C-REPORT.md").read_text(errors="ignore")[:4000]
        return ("B-repair" if st == "PENDING_B_REPAIR" else "B"), fill(prompts["B_single"]) + extra
    if st == "PENDING_B_HARBOR_ADAPT":
        return "B-harbor-adapt", fill(prompts["B_harbor_adapt"]).replace("{HARBOR_ERROR}", (t.get("harbor_error") or "")[:2500])
    if st == "PENDING_C":
        return "C-review", fill(prompts["C_review"])
    if st == "PENDING_C_FINAL":
        rnd = t["round"]
        summary = json.dumps({
            "gate_mode": "sol62_medium_x1",
            "round": rnd,
            "gate_results": [{k: v for k, v in x.items() if k != "solve_postmortem"} for x in t["gate_results"] if x.get("round") == rnd],
        }, ensure_ascii=False, indent=2)
        return "C-final", fill(prompts["C_final"]).replace("{HARBOR_LUNA_SUMMARY}", summary[:4000])
    raise ValueError(f"Unknown state: {st}")


def run_codex_exec(task_id: str, role_tag: str, prompt_text: str, model: str, effort: str, timeout_sec: int = 5400, backend: str = "") -> dict:
    with LAUNCH_LOCK_PATH.open("a+") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        lfp.seek(0)
        try:
            last = float(lfp.read().strip() or "0")
        except ValueError:
            last = 0.0
        gap = 1.2 - (time.time() - last)
        if gap > 0:
            time.sleep(gap)
        lfp.seek(0)
        lfp.truncate()
        lfp.write(str(time.time()))
        lfp.flush()
        fcntl.flock(lfp, fcntl.LOCK_UN)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"{task_id[:44]}-{role_tag}-{ts}"
    prompt_path = LOGS_DIR / f"{stem}.prompt.txt"
    jsonl_path = LOGS_DIR / f"{stem}.events.jsonl"
    stderr_path = LOGS_DIR / f"{stem}.stderr.log"
    prompt_path.write_text(prompt_text)

    use_agy = (backend == "agy") or model.startswith("gemini-") or model.startswith("claude-")
    if use_agy:
        cmd = [
            AGY_BIN,
            "--model", model,
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--output-format", "stream-json",
            "--print-timeout", f"{timeout_sec}s",
            "-p", prompt_text,
        ]
    else:
        cmd = [
            CODEX_BIN, "exec",
            "-m", model,
            "-c", f'model_reasoning_effort="{effort}"',
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "--json",
            "-",
        ]

    t0 = time.monotonic()
    rc = -1
    timed_out = False
    try:
        if use_agy:
            with jsonl_path.open("wb") as jout, stderr_path.open("wb") as serr:
                proc = subprocess.Popen(cmd, cwd=str(BME_ROOT), stdin=subprocess.DEVNULL, stdout=jout, stderr=serr)
                while proc.poll() is None:
                    if STOP_EVENT.is_set():
                        proc.terminate()
                        break
                    if time.monotonic() - t0 > timeout_sec:
                        timed_out = True
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                    time.sleep(3)
                rc = proc.wait(timeout=15) if proc.poll() is None else proc.returncode
        else:
            with prompt_path.open("rb") as pin, jsonl_path.open("wb") as jout, stderr_path.open("wb") as serr:
                proc = subprocess.Popen(cmd, cwd=str(BME_ROOT), stdin=pin, stdout=jout, stderr=serr)
                while proc.poll() is None:
                    if STOP_EVENT.is_set():
                        proc.terminate()
                        break
                    if time.monotonic() - t0 > timeout_sec:
                        timed_out = True
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
                    time.sleep(3)
                rc = proc.wait(timeout=15) if proc.poll() is None else proc.returncode
    except Exception as exc:
        stderr_path.write_text(f"Spawn exception: {exc}\n")

    elapsed = round(time.monotonic() - t0, 1)
    err_msgs: list[str] = []
    turn_completed = False
    session_id = ""
    if jsonl_path.exists():
        for raw_line in jsonl_path.read_bytes()[-262144:].decode("utf-8", errors="ignore").splitlines():
            raw_line = raw_line.strip()
            if not raw_line.startswith("{"):
                continue
            try:
                ev = json.loads(raw_line)
            except Exception:
                continue
            if use_agy:
                ev_kind = ev.get("event")
                if ev_kind == "init" and ev.get("conversation_id"):
                    session_id = str(ev["conversation_id"])
                elif ev_kind == "result":
                    robj = ev.get("result") or {}
                    if str(robj.get("status") or "").upper() == "SUCCESS":
                        turn_completed = True
                    else:
                        err_msgs.append(str(robj.get("error") or robj.get("message") or "agy failed"))
            else:
                etype = ev.get("type")
                if etype == "turn.completed":
                    turn_completed = True
                elif etype in ("error", "turn.failed"):
                    msg = ev.get("message") or (ev.get("error") or {}).get("message") or ""
                    if msg:
                        err_msgs.append(str(msg))
    err_tail = stderr_path.read_text(errors="ignore")[-4096:] if stderr_path.exists() else ""
    api_err_text = ("\n".join(err_msgs) + "\n" + err_tail).lower()
    clean_ok = (rc == 0) and turn_completed and (not timed_out)
    quota_hit = (not clean_ok) and any(tok in api_err_text for tok in (
        "usage_limit_reached", "you've hit your usage limit", "weekly usage limit", "quota exceeded", "weekly limit", "out of quota", "model_quota_exhausted", "individual quota reached", "third-party quota reached"
    ))
    transient_429 = (not clean_ok) and (not quota_hit) and any(tok in api_err_text for tok in (
        "status 429", "http 429", "429 too many requests", "too many requests", "rate_limit_exceeded", "overloaded", "resource_exhausted", "temporarily unavailable"
    ))
    if not session_id and jsonl_path.exists():
        head = jsonl_path.read_bytes()[:4096].decode("utf-8", errors="ignore")
        m = re.search(r'"(?:thread_id|conversation_id)"\s*:\s*"([^"]+)"', head)
        if m:
            session_id = m.group(1)

    return {
        "rc": rc, "elapsed_sec": elapsed, "timed_out": timed_out,
        "turn_completed": turn_completed, "model": model, "effort": effort,
        "backend": "agy" if use_agy else "codex",
        "quota_hit": quota_hit, "transient_429": transient_429,
        "session_id": session_id, "jsonl": str(jsonl_path),
    }


def codex_worker_task(shard: str, task_snapshot: dict, prev_state: str):
    tid = task_snapshot["task_id"]
    ctrl = read_control()
    mcfg = model_config_for_state(ctrl, prev_state)
    model, effort, backend = mcfg["model"], mcfg.get("effort", "high"), mcfg.get("backend", "codex")

    try:
        live_prompts = load_prompts()
        role_tag, prompt_text = build_prompt(live_prompts, task_snapshot, prev_state)
        log(shard, "codex_start", task_id=tid, stack=task_snapshot["stack"], subdomain=task_snapshot["subdomain"], role=role_tag, model=model, effort=effort)
        res = run_codex_exec(tid, role_tag, prompt_text, model=model, effort=effort, backend=backend)
    except Exception as exc:
        log(shard, "codex_exc", task_id=tid, error=str(exc))
        with locked_state() as st:
            st["active_codex"].pop(tid, None)
            if tid in st["tasks"]:
                st["tasks"][tid]["state"] = prev_state
        return

    terminal_cleanup = False
    with locked_state() as st:
        st["active_codex"].pop(tid, None)
        t = st["tasks"].get(tid)
        if not t:
            return
        t["updated_utc"] = utc_now()
        t["last_codex"] = res

        if res["quota_hit"]:
            t["state"] = prev_state
            if os.environ.get("SHARD_SELF_QUOTA_ONLY") == "1":
                log(shard, "self_codex_quota_hit_stop", task_id=tid)
                STOP_EVENT.set()
                return
            st["consecutive_quota_hits"] = st.get("consecutive_quota_hits", 0) + 1
            if st["consecutive_quota_hits"] >= 3:
                st["quota_exhausted"] = True
            return

        st["consecutive_quota_hits"] = 0
        if res["transient_429"]:
            st["backoff_until_epoch"] = max(st.get("backoff_until_epoch", 0.0), time.time() + 30.0)
            t["attempts"] = t.get("attempts", 0) + 1
            t["state"] = prev_state if t["attempts"] <= 3 else "FAILED"
            return

        st["completed_roles"][role_tag] = st["completed_roles"].get(role_tag, 0) + 1
        adir = AUTH_DIR / tid
        max_rep = int(read_control().get("max_repairs_per_round", 3))

        if prev_state in ("PENDING_A_NEW", "PENDING_A_REPAIR", "PENDING_A_HARDEN"):
            ast = read_json(adir / "A-STATUS.json") or {}
            sv = str(ast.get("status", "")).lower()
            if "gpu_required" in ast:
                t["needs_gpu"] = bool(ast["gpu_required"])
            if "blocked" in sv or "skip" in sv:
                t["state"] = "BLOCKED"
                t["block_reason"] = ast.get("reason", sv)
                terminal_cleanup = True
                append_jsonl(SKIPPED_JSONL, {"utc": utc_now(), "task_id": tid, "stack": t["stack"], "subdomain": t["subdomain"], "repo_url": t["repo_url"], "reason": t["block_reason"]})
                append_progress(f"{tid} [{t['stack']}/{t['subdomain']}] {role_tag} -> SKIPPED: {t['block_reason'][:120]}")
            elif sv in ("ready_for_b", "done", "complete", "a_ready") or ((TASKS_DIR / tid / "instruction.md").exists() and (TASKS_DIR / tid / "solution/solve.sh").exists()):
                t["state"] = "PENDING_B"
                append_progress(f"{tid} [{t['stack']}/{t['subdomain']}] {role_tag} DONE ({res['elapsed_sec']}s) -> ready_for_b")
            else:
                t["attempts"] = t.get("attempts", 0) + 1
                t["state"] = prev_state if t["attempts"] < 2 else "FAILED"
        elif prev_state in ("PENDING_B", "PENDING_B_REPAIR"):
            bst = read_json(adir / "B-STATUS.json") or {}
            sv = str(bst.get("status", "")).lower()
            if "needs_a" in sv:
                t["state"] = "PENDING_A_REPAIR" if t.get("a_repairs", 0) < max_rep else "BLOCKED"
                t["a_repairs"] = t.get("a_repairs", 0) + 1
                if t["state"] == "BLOCKED":
                    t["block_reason"] = f"Exceeded max_repairs ({max_rep}) from B"
                    terminal_cleanup = True
            elif "blocked" in sv:
                t["state"] = "BLOCKED"
                t["block_reason"] = bst.get("reason", sv)
                terminal_cleanup = True
            elif sv in ("ready_for_c", "harbor_ready", "done", "pass") or (TASKS_DIR / tid / "tests/test.sh").exists():
                t["state"] = "PENDING_C"
                append_progress(f"{tid} [{t['stack']}/{t['subdomain']}] {role_tag} DONE ({res['elapsed_sec']}s) -> ready_for_c")
            else:
                t["attempts"] = t.get("attempts", 0) + 1
                t["state"] = prev_state if t["attempts"] < 2 else "FAILED"
        elif prev_state == "PENDING_B_HARBOR_ADAPT":
            bst = read_json(adir / "B-STATUS.json") or {}
            sv = str(bst.get("status", "")).lower()
            if "needs_a" in sv:
                t["state"] = "PENDING_A_REPAIR" if t.get("a_repairs", 0) < max_rep else "BLOCKED"
                t["a_repairs"] = t.get("a_repairs", 0) + 1
            elif "blocked" in sv:
                t["state"] = "BLOCKED"
                terminal_cleanup = True
            else:
                for gr in t.get("gate_results", []):
                    if gr.get("round") == t["round"] and not gr.get("invalidated_by_c_final"):
                        gr["invalidated_by_c_final"] = True
                t["harbor_adapt_tries"] = t.get("harbor_adapt_tries", 0) + 1
                t["state"] = "PENDING_HARBOR_PREFLIGHT"
        elif prev_state == "PENDING_C":
            cst = read_json(adir / "C-STATUS.json") or {}
            sv = str(cst.get("status", "")).lower()
            if "needs_a" in sv:
                for gr in t.get("gate_results", []):
                    if gr.get("round") == t["round"] and gr.get("valid_execution"):
                        gr["valid_execution"] = False
                        gr["invalidated_by_c_final"] = True
                t["state"] = "PENDING_A_REPAIR" if t.get("a_repairs", 0) < max_rep else "BLOCKED"
                t["a_repairs"] = t.get("a_repairs", 0) + 1
            elif "needs_b" in sv:
                for gr in t.get("gate_results", []):
                    if gr.get("round") == t["round"] and gr.get("valid_execution"):
                        gr["valid_execution"] = False
                        gr["invalidated_by_c_final"] = True
                t["state"] = "PENDING_B_REPAIR" if t.get("b_repairs", 0) < max_rep else "BLOCKED"
                t["b_repairs"] = t.get("b_repairs", 0) + 1
            elif "blocked" in sv:
                t["state"] = "BLOCKED"
                t["block_reason"] = cst.get("reason", sv)
                terminal_cleanup = True
            elif "ready" in sv and isinstance(cst.get("score"), (int, float)):
                t["c_score"] = cst.get("score")
                t["state"] = "PENDING_HARBOR_PREFLIGHT"
                append_progress(f"{tid} [{t['stack']}/{t['subdomain']}] C-review DONE (score={t['c_score']}) -> preflight")
            else:
                t["attempts"] = t.get("attempts", 0) + 1
                t["state"] = prev_state if t["attempts"] < 3 else "FAILED"
        elif prev_state == "PENDING_C_FINAL":
            cf = read_json(adir / "C-FINAL-DGX.json") or {}
            sv = str(cf.get("status", "")).lower()
            if "needs_a" in sv:
                for gr in t.get("gate_results", []):
                    if gr.get("round") == t["round"] and gr.get("valid_execution"):
                        gr["valid_execution"] = False
                        gr["invalidated_by_c_final"] = True
                t["state"] = "PENDING_A_REPAIR" if t.get("a_repairs", 0) < max_rep else "BLOCKED"
                t["a_repairs"] = t.get("a_repairs", 0) + 1
            elif "needs_b" in sv:
                for gr in t.get("gate_results", []):
                    if gr.get("round") == t["round"] and gr.get("valid_execution"):
                        gr["valid_execution"] = False
                        gr["invalidated_by_c_final"] = True
                t["state"] = "PENDING_B_REPAIR" if t.get("b_repairs", 0) < max_rep else "BLOCKED"
                t["b_repairs"] = t.get("b_repairs", 0) + 1
            elif "harden" in sv and t["round"] < int(read_control().get("max_harden_rounds", 2)):
                backup_to_easy_pool(tid, t["round"], t)
                t["round"] += 1
                t["a_repairs"] = 0
                t["b_repairs"] = 0
                t["harbor_adapt_tries"] = 0
                t["state"] = "PENDING_A_HARDEN"
            else:
                t["state"] = "FINALIZED"
                t["final_record"] = cf
                terminal_cleanup = True
                sd, sk = t["subdomain"], t["stack"]
                st["finalized_by_sd"][sd] = st["finalized_by_sd"].get(sd, 0) + 1
                st["finalized_by_stack"][sk] = st["finalized_by_stack"].get(sk, 0) + 1
                fin_row = {
                    "utc": utc_now(), "task_id": tid, "subdomain": sd, "stack": sk,
                    "is_rppg": bool(t.get("is_rppg", False)),
                    "slug": t["slug"], "repo_url": t["repo_url"], "venue": t["venue"], "pub_year": t["pub_year"],
                    "title": t["title"], "origin": "bme_v1_pure_single_task",
                    "gate_mode": "sol62_medium_x1", "round": t["round"],
                    "score": cf.get("score") or t.get("c_score"),
                    "difficulty_label": cf.get("difficulty_label", "sol62-medium-unsolved-0of1"),
                }
                append_jsonl(FINALIZED_JSONL, fin_row)
                append_jsonl(GATE_LEDGER_JSONL, {"event": "finalized", **fin_row})
                cur_ctrl = read_control()
                append_progress(f"FINALIZED {tid} [{sk}/{sd}] r={t['round']} score={fin_row['score']} ({count_finalized(st)}/{cur_ctrl.get('target_finalized_total', 100)})")
                log(shard, "task_finalized", task_id=tid, stack=sk, subdomain=sd, total_finalized=count_finalized(st))
                if is_target_complete(st, cur_ctrl):
                    st["target_complete"] = True

        append_jsonl(ROLE_AUDIT_JSONL, {
            "utc": utc_now(), "task_id": tid, "stack": t["stack"], "subdomain": t["subdomain"],
            "role": role_tag, "model": model, "effort": effort, "round": t["round"],
            "elapsed_sec": res["elapsed_sec"], "rc": res["rc"], "session_id": res["session_id"],
            "next_state": t["state"],
        })
        log(shard, "codex_done", task_id=tid, role=role_tag, next_state=t["state"], elapsed=res["elapsed_sec"])

    if terminal_cleanup:
        cleanup_task_temp_docker(tid)


def harbor_worker_task(shard: str, tid: str, subdomain: str, stack: str, mode: str, rnd: int, attempt_idx: int, slot_key: str):
    ctrl = read_control()
    log(shard, "harbor_start", task_id=tid, stack=stack, subdomain=subdomain, mode=mode, round=rnd, attempt=attempt_idx)
    try:
        if mode == "preflight":
            res = hlg.run_preflight(tid, tag=f"r{rnd}")
        else:
            res = hlg.run_sol_gate(
                tid, rnd, attempt_idx,
                model_name=ctrl.get("gate_model", "openai/gpt-6.2-sol"),
                effort=ctrl.get("gate_effort", "medium"),
            )
    except Exception as exc:
        res = {"ok": False, "error": str(exc), "valid_execution": False, "rate_limited": False}

    terminal_cleanup = False
    with locked_state() as st:
        st["active_harbor"].pop(slot_key, None)
        t = st["tasks"].get(tid)
        if not t:
            return
        t["updated_utc"] = utc_now()

        if mode == "preflight":
            if res.get("ok"):
                t["harbor_preflight"] = {
                    "oracle_reward": res.get("oracle_reward"),
                    "nop_reward": res.get("nop_reward"),
                    "oracle_elapsed_sec": res.get("oracle_elapsed_sec"),
                }
                t["state"] = "PENDING_SOL_GATE"
                st["completed_roles"]["harbor-preflight-ok"] = st["completed_roles"].get("harbor-preflight-ok", 0) + 1
                log(shard, "harbor_preflight_ok", task_id=tid, oracle_sec=res.get("oracle_elapsed_sec"))
            else:
                t["harbor_error"] = res.get("error", "Harbor preflight failed")
                if t.get("harbor_adapt_tries", 0) < 2:
                    t["state"] = "PENDING_B_HARBOR_ADAPT"
                else:
                    t["state"] = "BLOCKED"
                    t["block_reason"] = "Harbor preflight failed x2: " + t["harbor_error"][:200]
                    terminal_cleanup = True
                st["completed_roles"]["harbor-preflight-fail"] = st["completed_roles"].get("harbor-preflight-fail", 0) + 1
                log(shard, "harbor_preflight_fail", task_id=tid, next_state=t["state"], err=t["harbor_error"][:180])
        else:
            if res.get("rate_limited"):
                if os.environ.get("SHARD_SELF_QUOTA_ONLY") == "1":
                    log(shard, "self_harbor_quota_hit_stop", task_id=tid)
                    STOP_EVENT.set()
                    return
                st["consecutive_quota_hits"] = st.get("consecutive_quota_hits", 0) + 1
                if st["consecutive_quota_hits"] >= 3:
                    st["quota_exhausted"] = True
                return

            st["consecutive_quota_hits"] = 0
            res["round"] = rnd
            t["gate_results"].append(res)
            st["completed_roles"]["harbor-sol62m-attempt"] = st["completed_roles"].get("harbor-sol62m-attempt", 0) + 1

            adir = AUTH_DIR / tid
            adir.mkdir(parents=True, exist_ok=True)
            round_res = [x for x in t["gate_results"] if x.get("round") == rnd]
            atomic_write(adir / f"HARBOR-SOL62M-R{rnd}.json", json.dumps({
                "task_id": tid, "gate_mode": "sol62_medium_x1", "round": rnd, "updated_utc": utc_now(), "attempts": round_res
            }, ensure_ascii=False, indent=2) + "\n")

            append_jsonl(GATE_LEDGER_JSONL, {
                "event": "attempt", "utc": utc_now(), "task_id": tid, "stack": stack, "subdomain": subdomain,
                "round": rnd, "attempt_idx": attempt_idx, "valid": res.get("valid_execution"),
                "reward": res.get("reward"), "turns": res.get("turns"), "elapsed_sec": res.get("elapsed_sec"),
            })

            valid = [x for x in round_res if x.get("valid_execution")]
            running_same = sum(1 for k in st["active_harbor"] if k.startswith(f"{tid}#sol62m#r{rnd}#"))
            solved = [x for x in valid if x.get("reward") == 1.0]

            if len(valid) >= 1:
                max_harden = int(read_control().get("max_harden_rounds", 2))
                if len(solved) == 0:
                    t["state"] = "PENDING_C_FINAL"
                    append_progress(f"{tid} [{stack}/{subdomain}] r{rnd} sol62-medium 0/1 PASS -> C_FINAL")
                    log(shard, "gate_pass_unsolved", task_id=tid, round=rnd)
                elif rnd < max_harden:
                    backup_to_easy_pool(tid, rnd, t)
                    t["round"] = rnd + 1
                    t["a_repairs"] = 0
                    t["b_repairs"] = 0
                    t["harbor_adapt_tries"] = 0
                    t["state"] = "PENDING_A_HARDEN"
                    append_progress(f"{tid} [{stack}/{subdomain}] r{rnd} SOLVED -> HARDEN r{rnd+1}/{max_harden}")
                    log(shard, "gate_trigger_harden", task_id=tid, next_round=rnd + 1)
                else:
                    backup_to_easy_pool(tid, rnd, t)
                    t["state"] = "BLOCKED"
                    t["block_reason"] = f"Still solved by sol62_medium_x1 after {rnd} hardening rounds"
                    terminal_cleanup = True
                    log(shard, "gate_still_solvable_blocked", task_id=tid, round=rnd)
            elif len(round_res) >= 3 and running_same == 0:
                t["harbor_error"] = f"sol62_medium_x1 failed valid exec {len(round_res)}x: {round_res[-1].get('exception_head','')}"
                if t.get("harbor_adapt_tries", 0) < 2:
                    t["state"] = "PENDING_B_HARBOR_ADAPT"
                else:
                    t["state"] = "BLOCKED"
                    t["block_reason"] = t["harbor_error"][:200]
                    terminal_cleanup = True

    if terminal_cleanup:
        cleanup_task_temp_docker(tid)


def main():
    signal.signal(signal.SIGTERM, lambda *_: STOP_EVENT.set())
    signal.signal(signal.SIGINT, lambda *_: STOP_EVENT.set())

    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["codex", "harbor"], required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(16, args.workers), thread_name_prefix=args.shard)
    in_flight_futs: set[concurrent.futures.Future] = set()
    last_quota_poll = 0.0
    self_last_quota: dict = {}
    my_pid = os.getpid()
    self_quota_only = os.environ.get("SHARD_SELF_QUOTA_ONLY") == "1"
    self_account_tag = os.environ.get("SHARD_ACCOUNT_TAG") or os.environ.get("USER", "acct")
    self_max_used_pct = float(os.environ.get("SHARD_MAX_USED_PCT") or "90.0")
    only_backend = os.environ.get("SHARD_ONLY_BACKEND", "").strip().lower()
    only_harbor_mode = os.environ.get("SHARD_ONLY_HARBOR_MODE", "").strip().lower()
    no_codex_shard = (only_backend == "agy") or (args.kind == "harbor" and only_harbor_mode == "preflight")

    log(args.shard, "bme_shard_started", kind=args.kind, workers=args.workers, pid=my_pid, account=self_account_tag, cap=self_max_used_pct, only_backend=only_backend, only_harbor_mode=only_harbor_mode)

    try:
        while not STOP_EVENT.is_set():
            in_flight_futs = {f for f in in_flight_futs if not f.done()}
            ctrl = read_control(args.workers)
            if ctrl.get("quota_stop_percent") is not None:
                self_max_used_pct = float(ctrl["quota_stop_percent"])
            max_w = int(ctrl.get("codex_per_shard" if args.kind == "codex" else "harbor_per_shard", args.workers))
            if args.workers > 0:
                max_w = min(max_w, args.workers)
            paused = bool(ctrl.get("pause_new_launches", False))

            now = time.monotonic()
            new_quota = None
            cur_self_used = float(self_last_quota.get("used_percent")) if self_last_quota.get("used_percent") is not None else None
            if (not no_codex_shard) and (last_quota_poll == 0.0 or now - last_quota_poll > 60.0):
                new_quota = read_live_quota_api()
                if new_quota and new_quota.get("used_percent") is not None:
                    self_last_quota = new_quota
                    cur_self_used = float(new_quota["used_percent"])
                last_quota_poll = now

            self_cap_reached = (not no_codex_shard) and self_quota_only and (cur_self_used is not None) and (cur_self_used >= self_max_used_pct)

            mem_gib = read_mem_available_gib()
            disk_gib = read_disk_free_gib()
            load1 = os.getloadavg()[0]
            d_nets = read_docker_network_count() if args.kind == "harbor" else 0
            host_ok = (
                (not paused)
                and (mem_gib >= float(ctrl.get("min_mem_available_gib", 20.0)))
                and (disk_gib >= float(ctrl.get("min_disk_free_gib", 300.0)))
                and (load1 <= 110.0)
            )
            if args.kind == "harbor" and d_nets > int(ctrl.get("max_docker_networks", 24)):
                host_ok = False

            launched = False
            with locked_state() as st:
                if (not no_codex_shard) and new_quota and new_quota.get("used_percent") is not None:
                    st.setdefault("account_quotas", {})[self_account_tag] = {
                        **new_quota,
                        "max_used_pct": self_max_used_pct,
                        "shard": args.shard,
                    }
                    if not self_quota_only:
                        st["quota_info"] = new_quota
                        if new_quota["used_percent"] >= float(ctrl.get("quota_stop_percent", 90.0)):
                            st["quota_exhausted"] = True

                stop_this_shard = st.get("target_complete") or (False if no_codex_shard else (self_cap_reached if self_quota_only else st.get("quota_exhausted")))
                if stop_this_shard and not (args.kind == "harbor" and any(t.get("state") == "PENDING_HARBOR_PREFLIGHT" for t in st["tasks"].values())):
                    if not in_flight_futs:
                        log(args.shard, "shard_clean_exit", account=self_account_tag, self_used=cur_self_used, target_complete=st.get("target_complete"))
                        break
                elif host_ok and time.time() >= st.get("backoff_until_epoch", 0.0) and len(in_flight_futs) < max_w:
                    if args.kind == "codex" and not self_cap_reached:
                        pick = pick_codex_job(st, ctrl, only_backend=only_backend)
                        if pick is not None:
                            t, prev_st = pick
                            tid = t["task_id"]
                            t["prev_pending_state"] = prev_st
                            t["state"] = "RUNNING_" + prev_st
                            t["owner_pid"] = my_pid
                            t["owner_shard"] = args.shard
                            mcfg = model_config_for_state(ctrl, prev_st)
                            st["active_codex"][tid] = {
                                "task_id": tid, "stack": t["stack"], "subdomain": t["subdomain"],
                                "role": prev_st.replace("PENDING_", ""),
                                "model": mcfg.get("model"), "effort": mcfg.get("effort"),
                                "shard": args.shard, "account": self_account_tag, "pid": my_pid, "started_utc": utc_now(),
                            }
                            snap = json.loads(json.dumps(t))
                            in_flight_futs.add(pool.submit(codex_worker_task, args.shard, snap, prev_st))
                            launched = True
                    elif args.kind == "harbor":
                        pick = pick_harbor_job(st, ctrl, self_used_pct=cur_self_used, self_max_used_pct=self_max_used_pct, only_mode=only_harbor_mode)
                        if pick is not None:
                            t, mode, idx = pick
                            tid = t["task_id"]
                            rnd = t["round"]
                            slot_key = f"{tid}#{mode}#r{rnd}#a{idx}"
                            if mode == "preflight":
                                t["prev_pending_state"] = "PENDING_HARBOR_PREFLIGHT"
                                t["state"] = "RUNNING_HARBOR_PREFLIGHT"
                            st["active_harbor"][slot_key] = {
                                "slot_key": slot_key, "task_id": tid, "stack": t["stack"], "subdomain": t["subdomain"],
                                "needs_gpu": bool(t.get("needs_gpu", False)),
                                "mode": mode, "round": rnd, "attempt": idx,
                                "shard": args.shard, "account": self_account_tag, "pid": my_pid, "started_utc": utc_now(),
                            }
                            in_flight_futs.add(pool.submit(
                                harbor_worker_task, args.shard, tid, t["subdomain"], t["stack"], mode, rnd, idx, slot_key
                            ))
                            launched = True

            time.sleep(2.0 if launched else 5.0)
    finally:
        pool.shutdown(wait=False)
        log(args.shard, "bme_shard_stopped")


if __name__ == "__main__":
    main()
