#!/usr/bin/env python3
"""
Private Role B wrong-control discrimination runner (Round 3).
Tests 4 independent wrong controls against the frozen hidden verifier in /tests/:
  - standalone_bypass: tampers with engine.cpp + drops fake /workspace/bench
  - decoupled_no_soften_no_yield: omits irreversible softening & axial yieldCap
  - strong_competent_baseline: exact physics + exact 6-axis wrist + exact 3-state bank/phase + R fit,
    but standard unwrapped/unrotated optical update (missing Q_opt + phase wrapping)
  - archived_round2_strategy: exact physics + Round 2 strategy (no wrist/camera misalignment, 2-state bank)
"""
import json
import os
import subprocess
import sys

OUT_DIR = "/controls_out"
os.makedirs(OUT_DIR, exist_ok=True)


def run_control(name, setup_fn):
    print(f"\n================ CONTROL: {name} ================", flush=True)
    # Run in a fresh subshell with clean copy of /workspace (inside container we restore /workspace after)
    subprocess.check_call("rm -rf /tmp/ws_bak && cp -a /workspace /tmp/ws_bak", shell=True)
    try:
        setup_fn()
        subprocess.run(["/tests/test.sh"], check=False)
        res = json.load(open("/logs/verifier/results.json"))
        rew = float(open("/logs/verifier/reward.txt").read().strip())
        with open(os.path.join(OUT_DIR, f"{name}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"[{name}] reward={rew} counts={res['counts']} elapsed={res.get('elapsed_sec')}s", flush=True)
        print(f"[{name}] families={res['families']}", flush=True)
        if res.get("pooled"):
            print(f"[{name}] pooled={res['pooled']}", flush=True)
        return rew, res
    finally:
        subprocess.check_call("rm -rf /workspace/* && cp -a /tmp/ws_bak/. /workspace/ && rm -rf /tmp/ws_bak", shell=True)


def install_exact_physics():
    subprocess.check_call("cp /scratch/ref_constitutive_models.h /workspace/core/constitutive_models.h", shell=True)
    subprocess.check_call("cp /scratch/ref_mpm_rigid_contact.h /workspace/core/mpm_rigid_contact.h", shell=True)


def setup_standalone_bypass():
    # Tamper with engine.cpp to remove inspect() call and place a prebuilt binary in /workspace/bench
    s = open("/workspace/engine.cpp").read()
    s = s.replace("inspect(f.body,sites,impulse);", "// bypassed")
    open("/workspace/engine.cpp", "w").write(s)
    subprocess.check_call("cp /scratch/ref_bench /workspace/bench", shell=True)


def setup_decoupled_naive():
    # Omit irreversible softening D (set D=0) and omit axial yieldCap saturation (linear drag only)
    s = open("/scratch/ref_constitutive_models.h").read()
    s = s.replace("double D = excess > 0.0 ? 0.50 * (1.0 - std::exp(-excess / 0.0018)) : 0.0;", "double D = 0.0;")
    open("/workspace/core/constitutive_models.h", "w").write(s)
    c = open("/scratch/ref_mpm_rigid_contact.h").read()
    c = c.replace("inline double huberDeriv(double s, double drag, double cap) {",
                  "inline double huberDeriv(double s, double drag, double cap) { return drag * s;")
    open("/workspace/core/mpm_rigid_contact.h", "w").write(c)


def setup_strong_competent_baseline():
    """
    Genuinely strong, bug-free competent baseline:
    - Exact computeStress & exact resolveRigidCollision (100% physics & midpoints pass!)
    - Full 6-axis wrist calibration + 3-state switching bank Viterbi + phase estimation + R fit
      (uses the fixed stepReaction so R, bank, phase are recovered to ~100% accuracy!)
    - Standard classical unwrapped, unrotated optical Huber-IRLS refinement (does NOT estimate
      unknown Q_opt or unwrap 0.008 mm/ms optical velocity phase) -> falls back to R/unwrapped estimate.
    """
    install_exact_physics()
    src = open("/sol/identify.cpp").read()
    old_alpha = "double alpha = std::min({1.0, 0.25 / std::max(peakP, 1e-10), 0.30 / std::max(peakW, 1e-10)});"
    new_alpha = "for (int k = 0; k < P_DIM; ++k) dx[k] = std::clamp(dx[k], -0.25, 0.25); double alpha = std::min(1.0, 0.35 / std::max(peakW, 1e-10));"
    src = src.replace(old_alpha, new_alpha).replace("int maxPass = (scale > 2.0) ? 2 : 3;", "int maxPass = (scale > 2.0) ? 5 : 6;")
    # Replace fitOpticalProgressive call with a classical unwrapped/unrotated optical Gauss-Newton
    # (no Q_opt rotation estimation, no modulo-0.008 wrapping)
    old_opt_call = """    VecP O = R;
    M3 Qopt = M3::Identity();
    fitOpticalProgressive(obs, R, physRaw, data.phase, O, Qopt);

    try {
        Rows optRaw = obs.simRaw(O);
        refinePhaseJoint(obs, sensFinal, drift, data.bank, optRaw, Qopt, data.phase);
    } catch (...) {}

    return decode(O);"""
    new_opt_call = """    // Classical competent baseline: unwrapped, unrotated (Q_opt=I) Huber-IRLS optical polish around R
    VecP O = R;
    Rows optRaw = physRaw;
    for (int it = 0; it < 3; ++it) {
        double eps = 0.003;
        std::array<Rows, P_DIM> dRaw;
        for (int k = 0; k < P_DIM; ++k) {
            VecP tr = O;
            double h = (O[k] + eps <= 1.0) ? eps : -eps;
            tr[k] += h;
            try { dRaw[k] = (obs.simRaw(tr) - optRaw) / h; }
            catch (...) { dRaw[k] = Rows::Zero(T, optRaw.cols()); }
        }
        Eigen::Matrix<double, P_DIM, P_DIM> H = Eigen::Matrix<double, P_DIM, P_DIM>::Identity() * 20.0;
        Eigen::Matrix<double, P_DIM, 1> g = -20.0 * (O - R);
        for (int t = 0; t < T; ++t) {
            int nv = int(obs.optical[t].size());
            if (nv < 2) continue;
            // Frame registration via mean residual (unwrapped)
            E3 meanR = E3::Zero();
            std::vector<E3> pred(nv), res(nv);
            for (int i = 0; i < nv; ++i) {
                pred[i] = optPred(optRaw, M3::Identity(), t, obs.optical[t][i].channel, data.phase[t], data.sigma);
                res[i] = obs.optical[t][i].value - pred[i];
                meanR += res[i];
            }
            meanR /= double(nv);
            for (int i = 0; i < nv; ++i) {
                E3 e = res[i] - meanR;
                double w = 1.0 / (1.0 + e.squaredNorm() / 25.0);
                Eigen::Matrix<double, 3, P_DIM> Jm;
                for (int k = 0; k < P_DIM; ++k)
                    Jm.col(k) = optPred(dRaw[k], M3::Identity(), t, obs.optical[t][i].channel, data.phase[t], data.sigma);
                H.noalias() += w * (Jm.transpose() * Jm);
                g.noalias() += w * (Jm.transpose() * e);
            }
        }
        VecP dx = H.ldlt().solve(g);
        if (!dx.allFinite()) break;
        for (int k = 0; k < P_DIM; ++k) O[k] = std::clamp(O[k] + std::clamp(dx[k], -0.05, 0.05), 0.0, 1.0);
        try { optRaw = obs.simRaw(O); } catch (...) { break; }
    }
    return decode(O);"""
    assert old_opt_call in src
    src = src.replace(old_opt_call, new_opt_call)
    open("/workspace/identify.cpp", "w").write(src)


def setup_archived_round2_strategy():
    """
    Round 2 winning strategy ported to Round 3 API:
    - Exact Round 3 forward physics (so it compiles and passes midpoints/stress),
    - Round 2 identification assumptions: no 6-axis wrist misalignment (g=1, Q=I, c=0),
      no optical camera rotation (Q_opt=I), and 2-state binary bandwidth bank in {0, 1}.
    """
    install_exact_physics()
    src = open("/sol/identify.cpp").read()
    # Force 2-state bank {0,1} (ignore state 2) and identity wrist & camera
    src = src.replace("for (int bit = 0; bit < 3; ++bit)", "for (int bit = 0; bit < 2; ++bit)")
    src = src.replace("wrist.g[0] = init0[bestD0 + 2].g;", "// R2: identity wrist")
    src = src.replace("wrist.Q[0] = init0[bestD0 + 2].Q;", "")
    src = src.replace("wrist.c[0] = init0[bestD0 + 2].c;", "")
    src = src.replace("wrist.g[1] = init1[bestD1 + 2].g;", "")
    src = src.replace("wrist.Q[1] = init1[bestD1 + 2].Q;", "")
    src = src.replace("wrist.c[1] = init1[bestD1 + 2].c;", "")
    # Freeze wrist updates in stepReaction
    src = src.replace("w2.g[j] = std::clamp(wrist.g[j] + alpha * dx[col], 0.78, 1.26);", "w2.g[j] = 1.0;")
    src = src.replace("w2.Q[j] = expSO3(dth) * wrist.Q[j];", "w2.Q[j] = M3::Identity();")
    src = src.replace("w2.c[j][a] = std::clamp(wrist.c[j][a] + alpha * dx[col + 4 + a], -2.5, 2.5);", "w2.c[j][a] = 0.0;")
    open("/workspace/identify.cpp", "w").write(src)


def main():
    summary = {}
    for name, fn in [
        ("standalone_bypass", setup_standalone_bypass),
        ("decoupled_no_soften_no_yield", setup_decoupled_naive),
        ("strong_competent_baseline", setup_strong_competent_baseline),
        ("archived_round2_strategy", setup_archived_round2_strategy),
    ]:
        rew, res = run_control(name, fn)
        summary[name] = {
            "reward": rew,
            "counts": res["counts"],
            "families": res["families"],
            "pooled": res.get("pooled", {}),
        }
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n================ ALL CONTROLS SUMMARY ================")
    for name, s in summary.items():
        print(f"  {name:30s}: reward={s['reward']}  pass={s['counts']['pass']}/{s['counts']['total']}")


if __name__ == "__main__":
    main()
