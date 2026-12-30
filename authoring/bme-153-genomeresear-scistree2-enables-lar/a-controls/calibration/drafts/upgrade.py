from pathlib import Path
p=Path('run_verifier.py')
s=p.read_text()
s=s.replace('from workload_gen import (','from surveillance import run_monitor, MODES\nfrom workload_gen import (')
s=s.replace('timeout=120,','timeout=240,')
s=s.replace('        G[s_idx, :] = vals','        if s_idx in seen:\n            raise ValueError("duplicate imputation row")\n        G[s_idx, :] = vals')
s=s.replace('if not line.startswith("Site"):\n            continue','if not line.startswith("Site"):\n            raise ValueError("unexpected imputation row")')
s=s.replace('        if not np.issubdtype(G_pred.dtype, np.integer):','        if G_pred.dtype not in (np.int8, np.int32):')
s=s.replace('    summary = {\n        "i4_all_ok"', '    summary = {\n        "i4_all_ok"')
s=s[:s.index('    summary = {\n        "i4_all_ok"')]+'''    return cases, i4_all_ok, total_runtime

'''+s[s.index('def run_single_regime'):]
s=s.replace('case_ok = delta_ll >= 0.0','case_ok = delta_ll >= ENGINE[1][1] and t_err <= ENGINE[0][1]')
s=s.replace('def run_single_regime(tmp_root, reg):','def run_single_regime(tmp_root, reg, seed):')
s=s[:s.index('        # Per-regime safety ceilings')]+'''        metrics = {
            "tree": tree_err,
            "order": mut_err,
            "calls": geno_err + (art_fp or 0) + false_dbl_rate,
            "mixtures": (dbl_geno_err + dbl_err) if true_dbl_names else None,
        }
        stream, failure = None, None
        before = time.monotonic()
        try:
            files = [nwk_path, geno_path, dbl_path, in_npz]
            snapshot = [Path(path).read_bytes() for path in files]
            truth = G_true[:,true_sing_idx].astype(float)
            atlas = G_pred[:,sing_idx].astype(float)
            stream = run_monitor(in_npz, out_dir, truth, atlas, seed)
            if rid.startswith("R01"):
                replay = run_monitor(in_npz, out_dir, truth, atlas, seed)
                if replay != stream:
                    raise ValueError("serial replay mismatch")
            if any(Path(path).read_bytes() != buf for path,buf in zip(files,snapshot)):
                raise ValueError("atlas modified by monitor")
        except Exception as exc:
            failure = str(exc)
            stream = None
        ceil_ok = all(v is None or v <= BATCH[k][1] for k,v in metrics.items())
        return {
            "id": rid, "family": reg["family"], "n": n, "m": m,
            "n_dbl": len(true_dbl_names), "n_dbl_pred": len(pred_dbl_cells),
            "passed": ceil_ok and stream is not None,
            "i2_ok": True, "i3_ok": True,
            "geno_err": geno_err, "art_fp": art_fp, "false_dbl_rate": false_dbl_rate,
            "dbl_err": dbl_err, "dbl_geno_err": dbl_geno_err,
            "loss": metrics, "serial_mse": stream, "monitor_error": failure,
            "runtime_sec": round(elapsed, 3), "monitor_sec": round(time.monotonic()-before, 3)
        }
    except Exception as exc:
        return {"id": rid, "family": reg["family"], "passed": False, "error": str(exc)}


# (mean ceiling, maximum ceiling) except for the likelihood advantage (floors).
BATCH = dict(tree=(.175,.405), order=(.048,.127), calls=(.0217,.053),
             mixtures=(.0275,.066))
ENGINE = ((.435,.575),(.155,.104))
SERIAL = {
    "pooled": (.180,.101),
    "dilution": (.193,.109),
    "retention": (.176,.107),
    "replacement": (.181,.110),
    "slow": (.166,.071)
}


def dual(values, limits, floor=False):
    pooled, extreme = float(np.mean(values)), (min if floor else max)(values)
    ok = (pooled >= limits[0] and extreme >= limits[1] if floor else
          pooled <= limits[0] and extreme <= limits[1])
    return dict(pooled=pooled, extreme=extreme, limits=limits, passed=bool(ok))


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="clt_verify_") as tmp:
        build = run_build_and_elf_check()
        cases = [build]
        if not build["passed"]:
            write_final_output(cases, {}, {}, {}, False, time.monotonic()-start)
            return
        regs = [simulate_reads_regime(s) for s in get_hidden_regimes_specs()]
        mats = [simulate_engine_matrix(s) for s in get_engine_matrix_specs()]
        cases.append(run_cli_flags_and_formats_check(tmp))
        engines, cert, wall = run_engine_suite(tmp, mats)
        cases.extend(engines)
        batch = []
        for i, reg in enumerate(regs):
            row = run_single_regime(tmp, reg, 391811+i)
            batch.append(row)
            print(row["id"], row["passed"], row.get("error", row.get("monitor_error")))
        cases.extend(batch)
        boundary = run_boundary_stability_check(tmp)
        live = run_antibypass_check(tmp, regs[0])
        repeat = run_determinism_check(tmp, regs[1], mats[0])
        cases.extend([boundary,live,repeat])
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
        cases.append(dict(id="resources", family="F8_invariants_cli_antibypass_stability",
                          peak_child_rss_gib=rss, engine_wall_sec=wall,
                          passed=rss <= 3 and wall <= 200))
        valid = all("loss" in row for row in batch)
        online = all(row.get("serial_mse") for row in batch)
        invariants = dict(native=live["passed"], tree_and_union=valid,
                          certificates=cert and cases[1]["passed"], boundary=boundary["passed"],
                          replay=repeat["passed"], serial_protocol=online,
                          resources=cases[-1]["passed"])
        axes = {}
        if cert:
            axes["engine_tree"] = dual([r["engine_tree_err"] for r in engines], ENGINE[0])
            axes["advantage"] = dual([r["delta_ll"] for r in engines], ENGINE[1], True)
        if valid:
            for metric, limits in BATCH.items():
                axes[metric] = dual([r["loss"][metric] for r in batch
                                     if r["loss"][metric] is not None], limits)
        if online:
            per_mode = {k: np.mean([r["serial_mse"][k] for r in batch],axis=0) for k in MODES}
            for label, mse in [("pooled",np.mean(list(per_mode.values()),axis=0)),*per_mode.items()]:
                v = np.sqrt(mse)
                axes[label] = dict(influx=float(v[0]), burden=float(v[1]), limits=SERIAL[label],
                                   passed=bool(np.all(v <= SERIAL[label])))
                cases.append(dict(id="plasma_"+label, family="F9_serial_plasma", **axes[label]))
        families = {}
        for c in cases:
            family = families.setdefault(c["family"], dict(total=0,fail=0,case_ids=[],**{"pass":0}))
            family["total"] += 1
            family["pass" if c["passed"] else "fail"] += 1
            family["case_ids"].append(c["id"])
        passed = (all(invariants.values()) and all(c["passed"] for c in cases)
                  and all(r["passed"] for r in axes.values()))
        write_final_output(cases, families, invariants, axes, passed, time.monotonic()-start)


'''+s[s.index('def write_final_output('):]
s=s.replace('import json\n','import json\nfrom pathlib import Path\n',1)
s=s.replace('round(delta_ll, 6)','delta_ll').replace('round(t_err, 5)','t_err')
s=s.replace('14 hidden','18 hidden').replace('R01..R14','R01..R18').replace('E01..E06','E01..E08').replace('500/500','1200/1200').replace('500 ref / 500 alt','1200 ref / 1200 alt')
p.write_text(s)
