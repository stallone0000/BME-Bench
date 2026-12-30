from pathlib import Path
raise SystemExit("Pilot generator retired after the threshold freeze. See freeze1.sha256 and run1.sh.")
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
src=(a.parents[1]/'easy-pool'/(a.name+'__round-0')/'tests/verify_blind.py').read_text()
s=src[:src.index('# Exact binary')]+'''from phantom import build, sim_replay_exact, REGIMES, PER
SEED = 18941
KEYS = ("decay", "adaptation", "tonic", "population", "evoked")
LIMITS = np.ones((5,5))


'''+src[src.index('def run_worker'):]
s=s.replace('runner_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_runner.py")','runner_path = os.path.join(stage_dir, "worker_runner.py")')
s=s.replace('        os.chmod(stage_dir, 0o555)','''        runner = os.path.join(stage_dir,"worker_runner.py")
        shutil.copyfile(os.path.join(os.path.dirname(__file__),"worker_runner.py"),runner)
        os.chmod(runner,0o644)
        os.chmod(stage_dir, 0o555)''')
s=s.replace('build_probe_antibypass()', 'build(91001,1,True)[0]').replace('build_probe_edge_cases()','build(92002,1,True)[0]')
s=s.replace('L_expected=12)','L_expected=19)').replace('L_expected=24)','L_expected=19)')
s=s.replace('main_batch, theta_true, cond_specs = build_main_12_conditions(seed=20260417)','main_batch, theta_true = build(SEED)').replace('main_216','main').replace('B=216 Hidden Graded Batch (12 conditions x 18 subjects across 6 families)','paired challenge')
s=s.replace('"""Blind independent verifier for regional calibration and perturbation replay."""','"""Grade a conditioned perturbation challenge."""')
s=s[:s.index('            B_per = 18')]+'''            table = []
            for j in range(len(REGIMES)):
                sl = slice(j*PER,(j+1)*PER)
                pe = np.abs(theta_hat[sl]-theta_true[sl])/main_batch["spread"][sl,None]
                fields = np.arcsinh(pe/.10).mean(axis=(0,1))
                delta = np.log1p(out_hat[sl,...,:2])-np.log1p(out_true[sl,...,:2])
                pop = np.arcsinh(np.abs(delta)/.015).mean()
                paired = delta[:,:,1,12:]-delta[:,:,0,12:]
                evoked = np.arcsinh(np.abs(paired)/.0005).mean()
                table.append([fields[:2].mean(), *fields[2:], pop, evoked])
            table.append(np.mean(table,axis=0))
            for j,name in enumerate(REGIMES+["pooled"]):
                metrics_summary[name] = dict(zip(KEYS,table[j]))
                for key,val,cap in zip(KEYS,table[j],LIMITS[j]):
                    record(name+"_"+key,name,val<=cap,f"{val:.8f} <= {cap:.6f}")
        else:
            record("main_replay_consistency","F0_main_contract_physics",False,"invalid main output")
    else:
        record("staged_execution_skipped", "F0_integrity", False, "file integrity check failed")

'''+s[s.index('    # Aggregate results'):]
(t/'tests/verify_blind.py').write_text(s)
