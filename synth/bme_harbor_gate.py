#!/usr/bin/env python3
"""Native Harbor 0.28.0 preflight (oracle/nop) and gpt-6.2-sol medium gate runner for BME-Bench."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BME_ROOT = Path("/data/shared/benchmarks/bme-bench")
BASE_TASKS = BME_ROOT / "tasks"
SYNTH_DIR = BME_ROOT / "synth"
JOBS_DIR = SYNTH_DIR / "harbor-jobs"

HARBOR_BIN = "/data/shared/envs/harbor-bench/bin/harbor"
SHIM_BIN = "/data/shared/benchmarks/dgx-synth-20261211/codex-proxy-shim"
REAL_CODEX_BIN = os.environ.get(
    "BME_REAL_CODEX_BIN",
    "/home/zhousongtang/.local/share/codex-vendor-0.180.0/bin/codex",
)
CODE_MODE_BIN = os.environ.get(
    "BME_CODE_MODE_BIN",
    "/home/zhousongtang/.local/share/codex-vendor-0.180.0/bin/codex-code-mode-host",
)
PROXY_SOCK = str(SYNTH_DIR / "run/openai-proxy.sock")


def clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    env["CODEX_FORCE_AUTH_JSON"] = "1"
    codex_home = env.get("CODEX_HOME") or str(Path.home() / ".codex")
    auth_p = Path(codex_home) / "auth.json"
    if auth_p.is_file() and not env.get("CODEX_AUTH_JSON_PATH"):
        env["CODEX_AUTH_JSON_PATH"] = str(auth_p)
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["HARBOR_FORCE_IPV4"] = "1"
    return env


def read_reward(trial_dir: Path) -> float | None:
    rf = trial_dir / "verifier/reward.txt"
    if not rf.exists():
        return None
    try:
        return float(rf.read_text().strip().splitlines()[0])
    except Exception:
        return None


def extract_solve_postmortem(codex_txt: Path) -> str:
    raw = codex_txt.read_text(errors="ignore")
    agent_msgs = []
    cmds = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") != "item.completed":
            continue
        item = ev.get("item") or {}
        itype = item.get("type")
        if itype == "agent_message" and item.get("text"):
            agent_msgs.append(str(item["text"]).strip()[:450])
        elif itype == "command_execution" and item.get("command"):
            cmd = str(item["command"]).strip().replace("\n", " ")[:180]
            cmds.append(f"[exit={item.get('exit_code')}] {cmd}")
    parts = [f"Total completed items: {len(agent_msgs)} agent messages, {len(cmds)} commands."]
    if agent_msgs:
        parts.append("--- Solver opening/mid/final reasoning & strategy ---")
        picked = agent_msgs[:2] + (agent_msgs[-3:] if len(agent_msgs) > 2 else [])
        for i, m in enumerate(picked, 1):
            parts.append(f"[msg {i}] {m}")
    if cmds:
        parts.append("--- Key commands executed by winning solver ---")
        for c in cmds[:14]:
            parts.append("  " + c)
        if len(cmds) > 14:
            parts.append(f"  ... ({len(cmds) - 14} more commands) ...")
            for c in cmds[-4:]:
                parts.append("  " + c)
    return "\n".join(parts)[:3500]


def parse_trial(trial_dir: Path) -> dict:
    info = {
        "trial_dir": str(trial_dir),
        "reward": read_reward(trial_dir),
        "exception": None,
        "exception_head": "",
        "rate_limited": False,
        "valid_execution": False,
        "turns": 0,
        "verifier_summary": "",
    }
    res_p = trial_dir / "result.json"
    if res_p.exists():
        try:
            rj = json.loads(res_p.read_text())
            exc = rj.get("exception_info")
            if isinstance(exc, dict) and exc.get("exception_type"):
                info["exception"] = exc.get("exception_type")
                info["exception_head"] = str(exc.get("exception_message", ""))[:400]
            vr = rj.get("verifier_result") or {}
            if info["reward"] is None and isinstance(vr.get("rewards"), dict):
                rv = vr["rewards"].get("reward")
                if rv is not None:
                    info["reward"] = float(rv)
        except Exception:
            pass

    exc_txt = trial_dir / "exception.txt"
    if exc_txt.exists() and not info["exception_head"]:
        info["exception_head"] = exc_txt.read_text(errors="ignore")[-400:]

    codex_txt = trial_dir / "agent/codex.txt"
    if codex_txt.exists():
        raw = codex_txt.read_text(errors="ignore")
        turns = raw.count('"type":"item.completed"')
        n_cmds = raw.count('"type":"command_execution"')
        info["turns"] = turns
        info["command_executions"] = n_cmds
        api_errs = []
        turn_completed = False
        reas_tokens = 0
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            et = ev.get("type")
            if et == "turn.completed":
                turn_completed = True
                reas_tokens += int((ev.get("usage") or {}).get("reasoning_output_tokens") or 0)
            elif et in ("error", "turn.failed"):
                msg = ev.get("message") or (ev.get("error") or {}).get("message") or ""
                if msg:
                    api_errs.append(str(msg).lower())
        info["reasoning_output_tokens"] = reas_tokens
        err_blob = "\n".join(api_errs)
        if (not turn_completed) and any(tok in err_blob for tok in ("usage_limit_reached", "you've hit your usage limit", "weekly usage limit")):
            info["rate_limited"] = True
        router_stub = (info["reward"] == 0.0) and (n_cmds < 2) and (reas_tokens == 0 or turns <= 2)
        if router_stub:
            info["router_refusal"] = True
            info["exception"] = info["exception"] or "SafetyRouterZeroCmdStub"
            info["exception_head"] = info["exception_head"] or f"0-command safety-router stub (turns={turns}, cmds={n_cmds}, reas={reas_tokens})"
        if info["reward"] is not None and not router_stub:
            if info["exception"] is None:
                info["valid_execution"] = True
            elif info["exception"] == "AgentTimeoutError" and turns > 0 and not info["rate_limited"]:
                info["valid_execution"] = True

    for vp in (trial_dir / "verifier/results.json", trial_dir / "verifier/test-stdout.txt"):
        if vp.exists():
            info["verifier_summary"] = vp.read_text(errors="ignore")[-600:]
            break

    if info.get("reward") == 1.0 and codex_txt.exists():
        info["solve_postmortem"] = extract_solve_postmortem(codex_txt)
    return info


def run_single_harbor(yaml_cfg: str, job_name: str, timeout_sec: int = 7200) -> dict:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_path = JOBS_DIR / job_name
    if job_path.exists():
        shutil.rmtree(job_path, ignore_errors=True)
    cfg_path = JOBS_DIR / f"{job_name}.yaml"
    cfg_path.write_text(yaml_cfg)

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [HARBOR_BIN, "run", "-c", str(cfg_path)],
            env=clean_env(),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        rc = proc.returncode
        out_tail = (proc.stdout + "\n" + proc.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        rc = 124
        out_tail = f"Harbor subprocess timeout after {timeout_sec}s"
    elapsed = round(time.monotonic() - t0, 2)

    trials = []
    if job_path.exists():
        for child in sorted(job_path.iterdir()):
            if child.is_dir() and ((child / "result.json").exists() or (child / "trial.log").exists()):
                trials.append(parse_trial(child))

    return {
        "job_name": job_name,
        "returncode": rc,
        "elapsed_sec": elapsed,
        "trials": trials,
        "output_tail": out_tail,
    }


def detect_task_timeouts(task_dir: Path) -> tuple[int, int]:
    agent_to = 3600
    verif_to = 600
    toml_p = task_dir / "task.toml"
    if toml_p.exists():
        txt = toml_p.read_text(errors="ignore")
        m_a = re.search(r"\[agent\][^\[]*?timeout_sec\s*=\s*(\d+)", txt, re.S)
        m_v = re.search(r"\[verifier\][^\[]*?timeout_sec\s*=\s*(\d+)", txt, re.S)
        if m_a:
            agent_to = max(1200, min(5400, int(m_a.group(1))))
        if m_v:
            verif_to = max(300, min(1800, int(m_v.group(1))))
    return agent_to, verif_to


def run_preflight(task_id: str, tag: str = "") -> dict:
    task_dir = BASE_TASKS / task_id
    if not task_dir.exists():
        return {"ok": False, "error": f"Task directory missing: {task_dir}"}
    _, verif_to = detect_task_timeouts(task_dir)
    sfx = f"-{tag}" if tag else f"-{int(time.time())}"

    def make_yaml(agent_name: str, job_name: str) -> str:
        return f"""job_name: {job_name}
jobs_dir: {JOBS_DIR}
n_attempts: 1
orchestrator:
  n_concurrent_trials: 1
environment:
  type: docker
  delete: true
agents:
  - name: {agent_name}
tasks:
  - path: {task_dir}
"""

    ora_job = f"bme-pf-{task_id[:30]}-ora{sfx}"
    nop_job = f"bme-pf-{task_id[:30]}-nop{sfx}"
    ora = run_single_harbor(make_yaml("oracle", ora_job), ora_job, timeout_sec=verif_to + 900)
    ora_t = ora["trials"][0] if ora["trials"] else {}
    ora_r = ora_t.get("reward")
    if ora_r != 1.0 or ora_t.get("exception"):
        return {
            "ok": False,
            "task_id": task_id,
            "oracle_reward": ora_r,
            "nop_reward": None,
            "oracle_elapsed_sec": ora["elapsed_sec"],
            "oracle_trial": ora_t,
            "error": f"Oracle preflight failed: reward={ora_r}, exc={ora_t.get('exception')}: {ora_t.get('exception_head') or ora['output_tail'][-400:]}",
        }

    nop = run_single_harbor(make_yaml("nop", nop_job), nop_job, timeout_sec=verif_to + 900)
    nop_t = nop["trials"][0] if nop["trials"] else {}
    nop_r = nop_t.get("reward")
    ok = (ora_r == 1.0) and (nop_r == 0.0) and (not nop_t.get("exception"))
    return {
        "ok": ok,
        "task_id": task_id,
        "oracle_reward": ora_r,
        "nop_reward": nop_r,
        "oracle_elapsed_sec": ora["elapsed_sec"],
        "nop_elapsed_sec": nop["elapsed_sec"],
        "oracle_trial": ora_t,
        "nop_trial": nop_t,
        "error": "" if ok else f"NOP preflight failed: reward={nop_r}, exc={nop_t.get('exception')}: {nop_t.get('exception_head') or nop['output_tail'][-400:]}",
    }


def run_sol_gate(
    task_id: str,
    round_num: int,
    attempt_idx: int,
    override_timeout: int | None = None,
    model_name: str = "openai/gpt-6.2-sol",
    effort: str = "medium",
) -> dict:
    task_dir = BASE_TASKS / task_id
    agent_to, verif_to = detect_task_timeouts(task_dir)
    if override_timeout:
        agent_to = override_timeout
    ts = int(time.time())
    job_name = f"bme-sol-{task_id[:24]}-r{round_num}-a{attempt_idx}-{ts}"
    yaml_cfg = f"""job_name: {job_name}
jobs_dir: {JOBS_DIR}
n_attempts: 1
orchestrator:
  n_concurrent_trials: 1
environment:
  type: docker
  delete: true
  mounts:
    - type: bind
      source: {SHIM_BIN}
      target: /usr/local/bin/codex
      read_only: true
    - type: bind
      source: {REAL_CODEX_BIN}
      target: /usr/local/bin/codex-real
      read_only: true
    - type: bind
      source: {CODE_MODE_BIN}
      target: /usr/local/bin/codex-code-mode-host
      read_only: true
    - type: bind
      source: {PROXY_SOCK}
      target: /run/openai-proxy.sock
      read_only: true
    - type: bind
      source: /etc/ssl/certs/ca-certificates.crt
      target: /etc/ssl/certs/ca-certificates.crt
      read_only: true
agents:
  - name: codex
    model_name: {model_name}
    override_timeout_sec: {agent_to}
    kwargs:
      reasoning_effort: {effort}
      web_search: disabled
      skip_install: true
    env:
      CODEX_FORCE_AUTH_JSON: "1"
      SSL_CERT_FILE: "/etc/ssl/certs/ca-certificates.crt"
tasks:
  - path: {task_dir}
"""
    res = run_single_harbor(yaml_cfg, job_name, timeout_sec=agent_to + verif_to + 600)
    t = res["trials"][0] if res["trials"] else {
        "reward": None,
        "exception": "HarborNoTrial",
        "exception_head": res["output_tail"][-400:],
        "rate_limited": "usage_limit_reached" in res["output_tail"].lower(),
        "valid_execution": False,
        "turns": 0,
    }
    t["elapsed_sec"] = res["elapsed_sec"]
    t["job_name"] = job_name
    t["attempt_idx"] = attempt_idx
    t["gate_mode"] = "sol62_medium_x1"
    t["gate_model"] = model_name
    t["gate_effort"] = effort
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--mode", choices=["preflight", "sol62m"], required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--override-timeout", type=int, default=None)
    args = ap.parse_args()
    res = run_preflight(args.task) if args.mode == "preflight" else run_sol_gate(args.task, args.round, args.attempt, args.override_timeout)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res.get("ok", True) else 1)
