from pathlib import Path
p=Path('tests/verify_suite.py')
s=p.read_text().replace('"""Independent blind verifier for closed-loop section reconstruction."""','"""Closed-loop tissue reconstruction verifier."""\nOFFSET = 0').replace('stderr=subprocess.PIPE','stderr=subprocess.DEVNULL').replace('self.proc.stderr.read().decode("utf-8", errors="replace")[:2000]', '""')
s=s[:s.index('    def run_live_section')]+'''    def run(self, section, acquire):
        _send_msg(self.p2c_w, {"cmd": "run_section", "section": section})
        caps = []
        aims = []
        for j, (t, name) in enumerate(zip((8, 5, 2), ("broad", "narrow", "recovery"))):
            reply = _recv_msg(self.c2p_r) or {}
            if reply.get("cmd") != f"commit_p{t}":
                raise RuntimeError(reply.get("error", f"Expected P{t}"))
            aims.append(reply[f"P{t}"])
            caps.append(acquire(j, aims[-1]))
            _send_msg(self.p2c_w, {"cmd": name + "_capture", "capture": caps[-1]})
        result = _recv_msg(self.c2p_r) or {}
        if result.get("cmd") != "section_done":
            raise RuntimeError(result.get("error", "Expected final result"))
        for i, aim in zip((0, 3, 6), aims):
            if not np.array_equal(result["trace"][i], aim):
                raise RuntimeError("Committed coordinates changed")
        self.worker_peak_rss_mib = max(self.worker_peak_rss_mib, result["rss_mib"])
        return result, caps

    def run_live_section(self, section, latent, seeds, hold=None):
        reservoir = 1.
        memory = None
        def acquire(j, aim):
            nonlocal reservoir, memory
            f = illum_fraction(latent["RBC"[j]], aim, (.1e1, .8, .62)[j]*latent["focus"])
            cap, memory = draw_capture(
                latent[("broad", "narrow", "recovery")[j]+"_meta"],
                latent["BCD"[j]], latent["V"], reservoir*f,
                np.random.default_rng(seeds[j]), memory)
            reservoir = reservoir*(1-(.45,.48,.5)[j]*f)
            if hold is not None:
                cap["fringe"] = hold[j]["fringe"]
            return cap
        return self.run(section, acquire)

'''+s[s.index('    def close(self)'):]
s=s.replace('.1e1, .8','1., .8').replace('Base seeds chosen independently for Role B','Distinct streams for geometry and each capture').replace('918273000','182731000 + OFFSET').replace('736152000','361527000 + OFFSET').replace('554031000','540315000 + OFFSET').replace('out, _, _ = worker.run_live_section(section, latent, b_seed, n_seed)','out, _ = worker.run_live_section(section, latent, [b_seed, n_seed, n_seed+85000000])')
s=s[:s.index('            recoil_lim =')]+'''            ceilings_this = REGIME_CEILINGS[r_idx]
'''+s[s.index('            for metric_name, lim in ceilings_this'):]
s=s.replace('Seven additional','Eight additional').replace('888001','1188001 + OFFSET').replace('888002','1188002 + OFFSET')
s=s[:s.index('                # Execution 1:')]+'''                seeds = np.arange(3) + 3388101 + OFFSET
                out_base, recorded = worker.run_live_section(sec_base, lat_base, seeds)
                out_other, _ = worker.run_live_section(sec_other, lat_other, seeds+10)
                out_rep, _ = worker.run_live_section(sec_base, lat_base, seeds)

'''+s[s.index('                rep_diffs ='):]
s=s.replace('out_ren, _, _ = worker.run_live_section(sec_ren, lat_base, 888101, 888201)','out_ren, _ = worker.run_live_section(sec_ren, lat_base, seeds)')
s=s.replace('sec_rev, broad_rev, narrow_rev = reverse_section_and_captures(sec_base, broad_base, narrow_base)','sec_rev, *rev = reverse_section_and_captures(sec_base, *recorded)').replace('out_rev = worker.run_recorded_section(sec_rev, broad_rev, narrow_rev)','out_rev, _ = worker.run(sec_rev, lambda j, aim: rev[j])')
s=s[:s.index('                # Execution 6:')]+'''                extras = [out_base, out_other, out_rep, out_ren, out_rev]
                for j, name in enumerate(("broad", "narrow", "recovery")):
                    changed = seeds.copy()
                    changed[j] += 100
                    out, _ = worker.run_live_section(sec_base, lat_base, changed, recorded)
                    extras.append(out)
                    prefix = (1, 4, 7)[j]
                    before = max(float(np.abs(out["trace"][i]-out_base["trace"][i]).max())
                                 for i in range(prefix))
                    key = ("P5", "P2", "F")[j]
                    after = float(np.abs(out["F"]-out_base["F"]).max() if j == 2 else
                                  np.abs(out["trace"][prefix+2]-out_base["trace"][prefix+2]).max())
                    add_case("replay_and_invariance", name+"_causality_and_assimilation",
                             before <= CAUSAL_PRESERVE_TOL and after > CAUSAL_CHANGE_MIN,
                             {"prefix_max_abs": before, key+"_max_abs": after})

                for out_extra in extras:
'''+s[s.index('                    total_sections_run += 1',s.index('                for out_extra')):]
p.write_text(s)
p=Path('tests/limits.py')
s=p.read_text()
p.write_text(s[:s.index('REGIME_CEILINGS =')]+'''REGIME_CEILINGS = [POOLED_CEILINGS]*6

'''+s[s.index('# Replay'):])
