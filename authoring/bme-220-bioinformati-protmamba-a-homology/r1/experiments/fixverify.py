from pathlib import Path
import re
p=Path('tests/verify_hidden.py')
s=p.read_text()
s=re.sub(r'(specs.append\(\(.*rows, spans), \d+\)\)',r'\1))',s).replace('r_list, sp_list, _ in specs','r_list, sp_list in specs')
s=s.replace('        # Original run','        # Original run').replace('            tr_err = fmt_err','''            tr_err = fmt_err
            if tr_err is None:
                ev = evaluate_replay(cal_orig, q_orig, ref_c["moved_prev_idx"], ref_c["handoff_idx"])
                if not ev["finite"] or ev["max_abs_E"] > MAX_EXCURSION:
                    tr_err = "Invalid state or excursion in integration probe"''')
s=s.replace('            if err is None and out_p != "":','''            if err is None and out_p != "":''')
s=s.replace('            cal_s, err = observer.check_compress_trace(ids_s, pos_s, item["key"])','''            if check_pack_output(ids_s, pos_s, ref) is not None:
                record(regime, sname, False, "compress mutated ids or positions")
                continue
            cal_s, err = observer.check_compress_trace(ref["ids"], ref["positions"], item["key"])''')
s=s.replace('        means = {}','''        # The family checks enforce the maximum within every regime.
        # Preserve the maxima explicitly so a pooled pass cannot mask a failure.
        suite_summary["worst_by_regime"] = {
            label: {
                k: max(per_family_report[d["name"]][k] for d in suite if d["regime"] == label)
                for k in FAMILY_CEILINGS
            } for label in sorted({d["regime"] for d in suite})
        }
        suite_summary["family_ceilings"] = FAMILY_CEILINGS
        suite_summary["excursion_ceiling"] = MAX_EXCURSION
        means = {}''')
s=s.replace('max|E|=', 'peak=').replace('non-finite E','non-finite replay').replace('# Resource checks: RSS <= 3 GiB, total time <= 600s','# Resource checks include scoring, before report serialization')
s=s.replace('            (ids_s, pos_s), out_p = call_no_stdout(core_fim.pack, item["rows"], item["spans"])','''            rows_s, spans_s = copy.deepcopy((item["rows"], item["spans"]))
            (ids_s, pos_s), out_p = call_no_stdout(core_fim.pack, rows_s, spans_s)
            if rows_s != item["rows"] or spans_s != item["spans"]:
                record(regime, sname, False, "pack mutated rows or spans")
                continue''')
s=s.replace('            tuples = list(tuples)','            tuples = list(tuples)')
p.write_text(s)
